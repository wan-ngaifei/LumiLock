"""Create a self-contained run from portable source templates and external assets."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("scene_blend", "test_labels", "test_root"):
        config[key] = str(resolve(config[key]))
    config["checkpoints"] = {key: str(resolve(value)) for key, value in config["checkpoints"].items()}
    executable = config.get("blender_executable", "blender")
    config["blender_executable"] = shutil.which(executable) or str(resolve(executable))
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dynamic_6d.example.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="Check external files; do not render or optimize")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--experiment", choices=["dynamic_6d", "resolution_ablation"], default="dynamic_6d")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    required = [Path(config["scene_blend"]), Path(config["test_labels"]), Path(config["test_root"]) / "reference_zero_pose.json", Path(config["blender_executable"]), *map(Path, config["checkpoints"].values())]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print(json.dumps({"validated": False, "missing_external_assets": missing}, indent=2))
        return 2
    for name, path in config["checkpoints"].items():
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if actual != config["checkpoint_sha256"][name]:
            raise ValueError(f"Checkpoint hash mismatch for {name}; update the config intentionally")
    if args.validate_only:
        print(json.dumps({"validated": True, "config": str(args.config)}, indent=2))
        return 0
    import torch  # Validate-only works without a CUDA context or model imports.

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run = (args.output or ROOT / "runs" / f"dynamic_6d_suite_{stamp}").resolve()
    run.mkdir(parents=True, exist_ok=False)
    for name in ("worker", "patterns", "clean_gate", "scenarios", "checkpoint_snapshot"):
        (run / name).mkdir()
    shutil.copytree(Path(__file__).parent, run / "code", ignore=shutil.ignore_patterns("__pycache__", ".cache"))
    if args.experiment == "resolution_ablation":
        source_dir = ROOT / "experiments/resolution_ablation"
        for filename in ("run_ablation.py", "report_ablation.py"):
            shutil.copy2(source_dir / filename, run / "code" / filename)
        core_path = run / "code/core.py"
        source_text = core_path.read_text(encoding="utf-8").replace("assert list(pattern.shape)==[1,3,40,40]", "assert pattern.ndim==4 and pattern.shape[:2]==(1,3) and pattern.shape[2]==pattern.shape[3] and pattern.shape[2] in [10,20,40,50,100]")
        core_path.write_text(source_text, encoding="utf-8")
    source = Path(config["checkpoints"]["spnv2"])
    payload = source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != config["checkpoint_sha256"]["spnv2"]:
        raise ValueError("Source best changed after validation; retry with an explicitly selected hash")
    snapshot = run / "checkpoint_snapshot/best_ema.pt"
    snapshot.write_bytes(payload)
    snapshot.chmod(0o444)
    ck = torch.load(snapshot, map_location="cpu", weights_only=False)
    provenance = {"source_path": str(source), "snapshot_path": str(snapshot), "epoch": ck["epoch"], "validation": ck["validation"], "sha256": digest}
    (snapshot.parent / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    config["checkpoints"]["spnv2"] = str(snapshot)
    labels = json.loads(Path(config["test_labels"]).read_text(encoding="utf-8"))
    by_id = {row["name"]: row for row in labels}
    names = config["candidate_ids"][:config.get("candidate_limit", 10)]
    candidates = [dict(by_id[name], fixed_fov_deg=config["fov_deg"]) for name in names] if args.experiment == "dynamic_6d" else labels
    selected = [] if args.experiment == "dynamic_6d" else labels
    for filename, value in {"config.json": config, "candidate_bases.json": candidates, "selected_poses.json": selected, "previous_clean_gate_summary.json": {"all_records": []}, "original_static_hashes.json": {}}.items():
        (run / filename).write_text(json.dumps(value, indent=2), encoding="utf-8")
    if args.experiment == "resolution_ablation":
        source_text = (run / "code/pipeline.py").read_text(encoding="utf-8")
        first = source_text.index(" run('clean_gate')")
        last = source_text.index("except Exception as e:", first)
        source_text = source_text[:first] + " run('run_ablation');run('report_ablation');status('complete')\n" + source_text[last:]
        (run / "code/pipeline.py").write_text(source_text, encoding="utf-8")
    env = dict(os.environ, LUMILOCK_PROJECT_ROOT=str(ROOT), LUMILOCK_RUN_DIR=str(run), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-u", str(run / "code/pipeline.py")]
    print(json.dumps({"run_directory": str(run), "command": command, "snapshot_sha256": digest}, indent=2))
    if args.detach:
        kwargs = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        with (run / "pipeline.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **kwargs)
        (run / "launch.json").write_text(json.dumps({"pid": process.pid}, indent=2), encoding="utf-8")
        return 0
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
