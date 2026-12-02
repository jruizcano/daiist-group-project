"""Local inference adapters for the project's saved CLIP and resale-price checkpoints."""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from safetensors.torch import load_file
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel

from analysis.train_front_back import ViewClassifier, prepare_photo

ROOT = Path(__file__).resolve().parent


def latest(directory, filename):
    paths = sorted(directory.glob("*/" + filename))
    if not paths:
        raise FileNotFoundError(f"Missing trained {filename} under {directory.name}.")
    return paths[-1].parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoder(run):
    return CLIPVisionModel(CLIPVisionConfig.from_pretrained(run, local_files_only=True))


class AttributeCLIP(nn.Module):
    def __init__(self, run, labels):
        super().__init__()
        self.encoder = encoder(run)
        self.heads = nn.ModuleDict({f"{task}_head": nn.Linear(self.encoder.config.hidden_size, len(names))
                                    for task, names in labels.items()})
        for key in ("mean", "std"):
            self.register_buffer(key, torch.empty(1, 3, 1, 1))
        self.load_state_dict(load_file(str(run / "intake.safetensors")))

    def forward(self, pixels):
        features = self.encoder(pixel_values=(pixels.float()/255 - self.mean)/self.std).pooler_output
        return {key.removesuffix("_head"): layer(features) for key, layer in self.heads.items()}


class Vision:
    def __init__(self, root=ROOT):
        # CPU inference leaves the laptop GPU available for its training job.
        torch.set_num_threads(2)
        front = latest(root / "models/front_back/v3", "best.safetensors")
        self.view = ViewClassifier(encoder(front)).eval()
        self.view.load_state_dict(load_file(str(front / "best.safetensors")))
        aux = latest(root / "models/clip_intake_v3", "intake.safetensors")
        self.versions = {"view_clip": front.name, "attribute_clip": aux.name}
        self.labels = read_json(aux / "labels.json")
        self.attributes = AttributeCLIP(aux, self.labels).eval()
        policy = aux / "intake_policy.json"
        self.gates = read_json(policy)["attributes"] if policy.is_file() else {}

    @torch.inference_mode()
    def inspect(self, image, side_threshold=.70, label_threshold=None):
        x = torch.from_numpy(prepare_photo(image).copy()).permute(2, 0, 1)[None]
        side = self.view(x)[0].softmax(0).tolist()
        values = self.attributes(x)
        view3 = dict(zip(self.labels["view"], values["view"][0].softmax(0).tolist()))
        scores = {"front": side[0], "back": side[1]}
        scores = {"front_back": scores, "three_views": view3}
        if label_threshold is None:
            label_threshold = self.gates.get("view", .70)
        hint = self.view_hint(scores, side_threshold, label_threshold)
        return hint, scores, {k:v[0].tolist() for k,v in values.items()}

    @staticmethod
    def view_hint(scores, side_threshold, label_threshold):
        sides = scores["front_back"]
        side = max(sides, key=sides.get)
        clear_side = round(sides[side], 6) >= side_threshold
        if label_threshold is not None and round(scores["three_views"]["brand"], 6) >= label_threshold:
            return "uncertain" if clear_side else "detail"
        return side if clear_side else "possible_detail"

    def update_pair(self, photos, attribute_threshold=.90):
        sides = {}
        for photo in photos:
            photo["scores"].pop("paired_visual_clues", None)
            sides.setdefault(photo["hint"], photo)
        if not {"front", "back"} <= sides.keys():
            return
        front, back = sides["front"], sides["back"]
        clues = {}
        for name in ("type", "pattern", "colors", "pilling", "condition", "cut", "stains", "stain_severity"):
            logits = torch.tensor([p["_logits"][name] for p in (front,back)]).mean(0)
            if name in ("cut", "colors"):
                probs = logits.sigmoid()
                score = float(torch.maximum(probs, 1-probs).min())
                candidate = [label for label,p in zip(self.labels[name],probs) if p >= .5]
            else:
                probs = logits.softmax(0)
                score = float(probs.max())
                candidate = self.labels[name][int(probs.argmax())]
            # Float32 softmax can return 0.8999997 at the nominal 90% boundary.
            score = round(score, 6)
            clues[name] = {"candidate": candidate, "score": score, "accepted": score >= attribute_threshold}
        if clues:
            front["scores"]["paired_visual_clues"] = {"photos":[front["id"], back["id"]], "fields":clues}


UNKNOWN = {"", "none", "n/a", "not applicable", "not in the list", "unknown", "missing"}


def clean(value):
    return " ".join(unicodedata.normalize("NFKC", str(value if value is not None else "").strip().casefold()).split())


class Pricer:
    def __init__(self, root=ROOT):
        run = latest(root / "models/pricing_v3", "benchmark.json")
        report = read_json(run / "benchmark.json")
        self.bands = report["bands"]
        info = report["protocols"]["Stratified"]["Resale"]
        self.version = run.name + "/" + info["families"]["CatBoost"]["model_file"]
        self.categories = info["categories"]
        if info["selected"] != "CatBoost":
            raise ValueError("The selected pricing benchmark has changed. Check its inference adapter.")
        self.levels = info["levels"]["cut"]
        self.model = CatBoostClassifier()
        self.model.load_model(str(run / info["families"]["CatBoost"]["model_file"]))

    def log_attributes(self, features):
        """Only save values in the training vocabulary. Seller text stays in the session."""
        safe = {}
        for field, raw in features.items():
            if not raw:
                safe[field] = None
            elif field in ("holes", "stains") and raw in {"No", "None", "Yes", "Minor", "Major"}:
                safe[field] = raw
            elif field == "cut":
                cuts = [clean(v) for v in re.split(r"[,|]", str(raw))]
                safe[field] = [v if v in self.levels else "[other]" for v in cuts]
            else:
                value = clean(raw)
                safe[field] = value if value in self.categories.get(field, ()) else "[other]"
        return safe

    def model_row(self, features):
        row = {}
        for name in ("type", "stains", "pilling", "holes", "brand"):
            value = clean(features.get(name))
            if name in ("stains", "holes") and value in ("no", "none", "yes"):
                value = "present, severity unknown" if value == "yes" else "absent"
            row[name] = "[unknown]" if value in UNKNOWN else value
        row["brand"] = re.sub(r"\s*&\s*", "&", row["brand"])
        cuts = {clean(v) for v in re.split(r"[,|]", features.get("cut") or "")} - UNKNOWN or {"[unknown]"}
        row["cut_set"] = " | ".join(sorted(cuts))
        pooled = {c if c in self.levels else "[other]" for c in cuts}
        row.update({f"cut_{i}": int(tag in pooled) for i, tag in enumerate(self.levels)})
        return row

    def probabilities(self, records):
        frame = pd.DataFrame([self.model_row(record) for record in records], columns=self.model.feature_names_)
        return self.model.predict_proba(frame, thread_count=2)

    def explain(self, features, band):
        """One-field-at-a-time sensitivity of the actual selected band's probability."""
        fields = ("type", "brand", "cut", "pilling", "holes", "stains")
        records = [features] + [{**features, name: None} for name in fields]
        scores = self.probabilities(records)
        bands = [self.bands[int(i)] for i in self.model.classes_]
        winner = bands.index(band)
        changes = [{"field": name, "delta": float(scores[0, winner] - scores[i, winner]),
                    "without_band": bands[int(np.argmax(scores[i]))], "supplied": bool(features.get(name))}
                   for i, name in enumerate(fields, 1)]
        return {"band": band, "probabilities": dict(zip(bands, map(float, scores[0]))),
                "changes": sorted(changes, key=lambda row: -abs(row["delta"]))}

    def estimate(self, features):
        probs = self.probabilities([features])[0]
        rank = int(self.model.classes_[np.argmax(probs)])
        band = self.bands[rank]
        # The model predicts a band. The display policy picks a concrete asking price.
        prices = {"<50": 25, "50-100": 75, "100-150": 125, "150-250": 200, "250-400": 325, ">400": 425}
        return {"amount": prices[band], "currency": "SEK", "band": band,
                "rule": "Starting point 25 kr above the lower limit." if band == ">400" else
                        "Midpoint of the predicted band, treating its lower limit as 0 kr." if band == "<50" else
                        "Midpoint of the predicted resale band."}
