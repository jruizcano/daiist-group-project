"""Fine-tune a CLIP ViT-B/32 image encoder to recognize front and back garment photos."""

import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import random
import tarfile
import tempfile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import load_file, save_file
from transformers import CLIPVisionConfig, CLIPVisionModel

LABELS = ("front", "back")
BASE = "sentence-transformers/clip-ViT-B-32"
REVISION = "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f"
MANIFEST = Path("data/processed/circular_fashion_routes_v1.jsonl")
ARCHIVE = Path("data/raw/circular_fashion_v1.tar.gz")
SIZE = 224
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def project_root():
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for folder in (start, *start.parents):
            if (folder / MANIFEST).is_file():
                return folder
    raise FileNotFoundError(f"Run from the repository containing {MANIFEST}, or pass --root.")


def split_images(manifest, seed):
    """Split complete garment pairs before expanding to image rows."""
    garments = {}
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if all(view in row["images"] for view in LABELS):
                if row["item"] in garments:
                    raise ValueError(f"Repeated garment key: {row['item']}")
                garments[row["item"]] = row["images"]
    keys = sorted(garments)
    random.Random(seed).shuffle(keys)
    heldout = max(1, round(len(keys) * .1))
    if len(keys) <= 2 * heldout:
        raise ValueError("At least three paired garments are required.")
    groups = {"train": keys[2*heldout:], "validation": keys[:heldout], "test": keys[heldout:2*heldout]}
    rows = [(key, garments[key][view], label, group)
            for group, group_keys in groups.items() for key in group_keys for label, view in enumerate(LABELS)]
    if len({r[1] for r in rows}) != len(rows):
        raise ValueError("A photo path appears more than once in the paired manifest.")
    return rows


def prepare_photo(photo):
    rgb = ImageOps.exif_transpose(photo).convert("RGB")
    padded = ImageOps.pad(rgb, (SIZE, SIZE), method=Image.Resampling.BICUBIC, color=(123, 117, 104))
    return np.asarray(padded, dtype=np.uint8)


def prepare_pixels(archive, rows, path):
    """Use a temporary disk-backed array to avoid keeping all decoded photos in RAM."""
    positions = {row[1]: i for i, row in enumerate(rows)}
    pixels = np.lib.format.open_memmap(path, mode="w+", dtype="uint8", shape=(len(rows), SIZE, SIZE, 3))
    import io
    with gzip.open(archive, "rb") as stream, tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as tar:
        for member in tar:
            if member.isfile() and member.name in positions:
                i = positions.pop(member.name)
                with Image.open(io.BytesIO(tar.extractfile(member).read())) as photo:
                    pixels[i] = prepare_photo(photo)
    if positions:
        raise ValueError(f"{len(positions)} requested images were absent from the archive.")
    pixels.flush()
    del pixels


class GarmentViews(Dataset):
    def __init__(self, path, rows, group):
        self.path = path
        self.examples = [(i, r[2]) for i, r in enumerate(rows) if r[3] == group]
        self.pixels = None

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        if self.pixels is None:
            self.pixels = np.load(self.path, mmap_mode="r")
        i, label = self.examples[index]
        return torch.from_numpy(self.pixels[i].copy()).permute(2, 0, 1), label


class ViewClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, len(LABELS))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, pixels):
        x = (pixels.float().div(255) - self.mean) / self.std
        return self.head(self.encoder(pixel_values=x).pooler_output)


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    matrix = torch.zeros(2, 2, dtype=torch.long)
    for pixels, labels in loader:
        pixels = pixels.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(pixels)
            loss = nn.functional.cross_entropy(logits, labels)
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        loss_sum += loss.item() * len(labels)
        codes = (2 * labels + logits.detach().argmax(1)).cpu()
        matrix += torch.bincount(codes, minlength=4).reshape(2, 2)
    n = matrix.sum().item()
    recall = matrix.diag() / matrix.sum(1).clamp_min(1)
    precision = matrix.diag() / matrix.sum(0).clamp_min(1)
    f1 = 2 * recall * precision / (recall + precision).clamp_min(1e-12)
    return {"loss": loss_sum / n, "accuracy": matrix.diag().sum().item() / n,
            "macro_f1": f1.mean().item(), "confusion_true_by_predicted": matrix.tolist(),
            "recall": dict(zip(LABELS, recall.tolist())), "images": n}


def train(root, epochs=8, batch_size=8, seed=42):
    if min(epochs, batch_size) < 1:
        raise ValueError("Epochs and batch size must be positive.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a CUDA-enabled PyTorch environment.")
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    gpu_count = torch.cuda.device_count()
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(gpu_count)], flush=True)
    rows = split_images(root / MANIFEST, seed)
    split_counts = dict(Counter(r[3] for r in rows))
    print("Images per split:", split_counts, flush=True)
    encoder, loading = CLIPVisionModel.from_pretrained(
        BASE, revision=REVISION, subfolder="0_CLIPModel", use_safetensors=True,
        output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Incomplete pretrained vision encoder: {loading['missing_keys']}, {loading['mismatched_keys']}")
    encoder.requires_grad_(False)
    encoder.vision_model.encoder.layers[-1].requires_grad_(True)
    encoder.vision_model.post_layernorm.requires_grad_(True)
    classifier = ViewClassifier(encoder).to(device)
    model = nn.DataParallel(classifier) if gpu_count > 1 else classifier
    optimizer = torch.optim.AdamW([
        {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": 1e-5},
        {"params": classifier.head.parameters(), "lr": 3e-4}], weight_decay=.01)
    scaler = torch.cuda.amp.GradScaler()
    run = root / "models" / "front_back" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True, exist_ok=False)
    encoder.config.save_pretrained(run)
    history, best_loss, best_epoch = [], float("inf"), 0
    print("Run directory:", run, flush=True)
    with tempfile.TemporaryDirectory(dir=run) as staging:
        pixels = Path(staging) / "views.npy"
        print("Preparing paired photos from the original archive...", flush=True)
        prepare_pixels(root / ARCHIVE, rows, pixels)
        sets = {g: GarmentViews(pixels, rows, g) for g in split_counts}
        loaders = {g: DataLoader(ds, batch_size=batch_size * gpu_count, shuffle=(g == "train"),
                                 num_workers=0, pin_memory=True) for g, ds in sets.items()}
        try:
            for epoch in range(1, epochs + 1):
                fit = run_epoch(model, loaders["train"], device, optimizer, scaler)
                valid = run_epoch(model, loaders["validation"], device)
                history.append({"epoch": epoch, "train": fit, "validation": valid})
                print(f"Epoch {epoch}/{epochs}: train loss {fit['loss']:.4f}, validation loss "
                      f"{valid['loss']:.4f}, validation accuracy {valid['accuracy']:.1%}", flush=True)
                if valid["loss"] < best_loss:
                    best_loss, best_epoch = valid["loss"], epoch
                    weights = {k: v.detach().cpu().contiguous() for k, v in classifier.state_dict().items()}
                    save_file(weights, str(run / "best.safetensors"))
                    del weights
            classifier.load_state_dict(load_file(str(run / "best.safetensors")))
            test = run_epoch(model, loaders["test"], device)
        finally:
            # Release Windows memory mappings before the temporary directory is removed.
            for ds in sets.values():
                ds.pixels = None
    report = {"base": BASE, "revision": REVISION, "labels": list(LABELS), "seed": seed,
              "batch_per_gpu": batch_size, "gpus": [torch.cuda.get_device_name(i) for i in range(gpu_count)],
              "split_images": split_counts, "manifest_sha256": hashlib.sha256((root / MANIFEST).read_bytes()).hexdigest(),
              "best_epoch": best_epoch, "history": history, "test": test}
    (run / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Best epoch {best_epoch}. Held-out accuracy {test['accuracy']:.1%}, macro F1 {test['macro_f1']:.3f}.")
    return run, report


@torch.inference_mode()
def predict(run, image_path):
    """Load the selected checkpoint locally and classify one photo."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViewClassifier(CLIPVisionModel(CLIPVisionConfig.from_pretrained(run, local_files_only=True)))
    model.load_state_dict(load_file(str(run / "best.safetensors")))
    model.to(device).eval()
    with Image.open(image_path) as photo:
        pixels = torch.from_numpy(prepare_photo(photo).copy()).permute(2, 0, 1).unsqueeze(0)
    scores = model(pixels.to(device)).softmax(1)[0].tolist()
    return {"view": LABELS[int(np.argmax(scores))], "scores": dict(zip(LABELS, scores))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Repository containing data/raw and data/processed")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8, help="Images per GPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predict", nargs=2, metavar=("RUN_DIRECTORY", "PHOTO"))
    args = parser.parse_args()
    if args.predict:
        print(predict(Path(args.predict[0]), Path(args.predict[1])))
    else:
        train(args.root or project_root(), args.epochs, args.batch_size, args.seed)
