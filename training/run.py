"""Explicit prepare/render/train commands; rendering is never a resume side effect."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def resolve(value: str) -> str:
    path = Path(value).expanduser()
    return str(path.resolve() if path.is_absolute() else (ROOT / path).resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "render", "train"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.example.json")
    parser.add_argument("--model", choices=["spnv2", "resnet50"], default="spnv2")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.action == "prepare":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        config["source_scene"] = resolve(config["source_scene"])
        config["asset"]["path"] = resolve(config["asset"]["path"])
        config["training"]["initial_checkpoint"] = resolve(config["training"]["initial_checkpoint"])
        if args.dry_run:
            print(json.dumps({"run": str(run), "config": config}, indent=2))
            return 0
        run.mkdir(parents=True, exist_ok=False)
        for path in ["assets", "training", "data/train", "data/val", "data/test", "data/pitch"]:
            (run / path).mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return 0
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    env = dict(os.environ, LUMILOCK_TRAINING_RUN=str(run), PYTHONDONTWRITEBYTECODE="1")
    if args.action == "render":
        if any((run / "data").glob("*/*.png")):
            raise RuntimeError("Render output is not empty; use a separate run directory")
        blender = shutil.which(config.get("blender_executable", "blender")) or resolve(config["blender_executable"])
        command = [blender, "-b", config["source_scene"], "-t", "8", "--python", str(ROOT / "training/render_dataset.py")]
    else:
        command = [sys.executable, "-u", str(ROOT / "training/train.py"), "--model", args.model]
        if args.resume:
            command += ["--resume", str(args.resume.resolve())]
    print(json.dumps({"command": command, "run_directory": str(run)}, indent=2))
    return 0 if args.dry_run else subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
