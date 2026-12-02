"""Install the local Listing Studio runtime and launch it with the trained weights."""

import argparse
import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

from env import load_env


ROOT = Path(__file__).resolve().parent


def executable(environment, name):
    if os.name == "nt":
        return environment / "Scripts" / (name + ".exe")
    return environment / "bin" / name


def sync_runtime():
    uv = shutil.which("uv")
    if not uv:
        tools = ROOT / ".demo-tools"
        uv = executable(tools, "uv")
        if not uv.is_file():
            print("Installing uv in a local tools environment…", flush=True)
            venv.EnvBuilder(with_pip=True).create(tools)
            subprocess.run([executable(tools, "python"), "-m", "pip", "install", "uv==0.12.17"], check=True)
    project_env = ROOT / ".venv"
    print("Setting up the locked Python 3.12 runtime…", flush=True)
    subprocess.run([uv, "sync", "--locked", "--no-dev", "--python", "3.12"], cwd=ROOT,
                   env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(project_env)}, check=True)
    return executable(project_env, "python")


def latest_run(directory, metadata):
    matches = sorted((ROOT / "models" / directory).glob("*/" + metadata))
    if not matches:
        raise RuntimeError(f"Missing {metadata} under models/{directory}. Use a checkout containing the trained models.")
    return matches[-1].parent


def available(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as file:
        return not file.read(64).startswith(b"version https://git-lfs.github.com/spec/")


def install_weights():
    front = latest_run("front_back/v3", "config.json")
    intake = latest_run("clip_intake_v3", "labels.json")
    pricing = latest_run("pricing_v3", "benchmark.json")
    benchmark = json.loads((pricing / "benchmark.json").read_text(encoding="utf-8"))
    catboost = benchmark["protocols"]["Stratified"]["Resale"]["families"]["CatBoost"]["model_file"]
    weights = [front / "best.safetensors", intake / "intake.safetensors", pricing / catboost]
    missing = [path.relative_to(ROOT).as_posix() for path in weights if not available(path)]
    if not missing:
        print("The three demo checkpoints are already present.", flush=True)
        return
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        raise RuntimeError("The weights need downloading. Clone the project with Git and rerun this script in the clone.")
    if subprocess.run(["git", "lfs", "version"], cwd=ROOT, capture_output=True).returncode:
        raise RuntimeError("Install Git LFS (https://git-lfs.com), then rerun this script to fetch the weights.")
    print("Downloading the demo checkpoints with Git LFS…", flush=True)
    subprocess.run(["git", "lfs", "pull", "--include=" + ",".join(missing), "--exclude="], cwd=ROOT, check=True)
    for path in weights:
        if not available(path):
            raise RuntimeError(f"Could not retrieve {path.relative_to(ROOT)}. Check the clone's LFS remote and access.")


def configure_intake():
    load_env()
    if any(os.getenv(key, "").strip() for key in ("GEMINI_API_KEY", "OPEN_AI_KEY")):
        return
    if sys.stdin.isatty():
        choice = input("Live intake provider [1 = Gemini, 2 = OpenAI, Enter = saved demo]: ").strip()
        if choice:
            names = {"1": "GEMINI_API_KEY", "2": "OPEN_AI_KEY"}
            if choice not in names:
                raise RuntimeError("Choose 1, 2 or Enter.")
            secret = getpass.getpass("API key (hidden, for this session): ").strip()
            if secret:
                os.environ[names[choice]] = secret
                return
    print("Saved demo: choose a prepared garment, turn on Developer mode, then open Models > View saved Gemini run.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--no-browser", action="store_true", help="Start the studio without opening a browser.")
    args = parser.parse_args()
    install_weights()
    python = sync_runtime()
    configure_intake()
    command = [python, str(ROOT / "listing_app.py"), "--port", str(args.port)]
    if not args.no_browser:
        command.append("--open")
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Demo setup: {error}")
