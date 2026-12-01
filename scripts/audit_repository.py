"""Audit actual Git-index blobs before committing; never prints secret values."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def audit() -> dict:
    denied_dirs = {".runtime", ".venv", "__pycache__", "runs", "outputs", "checkpoint_snapshot", "datasets", "rendered_datasets"}
    denied_ext = {".pt", ".pth", ".ckpt", ".onnx", ".blend", ".blend1", ".exr", ".mp4", ".gif", ".pem", ".key", ".safetensors"}
    patterns = {
        "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        "github_token": re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
        "service_key": re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b|\bAKIA[A-Z0-9]{16}\b"),
        "literal_secret_assignment": re.compile(rb'''(?i)\b(?:token|password|secret|api_key)\b\s*[:=]\s*["'][A-Za-z0-9_+/=-]{20,}["']'''),
        "private_home_path": re.compile(rb"(?i)[a-z]:[\\/]Users[\\/][a-z0-9_.-]+[\\/]"),
        "private_server_path": re.compile(rb"/root/" + rb"autodl-tmp(?:/|\b)"),
        "server_connection": re.compile(rb"(?i)connect\.[a-z0-9_-]+\.seetacloud\.com|\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    }
    try:
        private_email = git("config", "--global", "--get", "user.email").strip()
        if private_email and b"noreply" not in private_email:
            patterns["private_author_email"] = re.compile(re.escape(private_email))
    except subprocess.CalledProcessError:
        pass
    files, findings = [], []
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, oid, stage = metadata.decode().split()
        path = raw_path.decode("utf-8")
        if stage != "0" or mode not in {"100644", "100755"}:
            findings.append({"path": path, "kind": "unsupported_index_mode_or_conflict"})
            continue
        blob = git("cat-file", "blob", oid)
        files.append({"path": path, "bytes": len(blob), "blob_sha": oid})
        parts = set(Path(path).parts)
        if parts & denied_dirs or any(p.startswith(".venv") for p in parts) or Path(path).suffix.lower() in denied_ext or Path(path).name == ".env":
            findings.append({"path": path, "kind": "forbidden_artifact"})
        if len(blob) > 10 * 1024 * 1024:
            findings.append({"path": path, "kind": "over_10_MiB", "bytes": len(blob)})
        # Binary fixtures are size/type checked; credential patterns apply to text.
        if b"\0" not in blob:
            for kind, pattern in patterns.items():
                for match in pattern.finditer(blob):
                    findings.append({"path": path, "kind": kind, "line": blob[:match.start()].count(b"\n") + 1})
    return {
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "top_10": sorted(files, key=lambda f: f["bytes"], reverse=True)[:10],
        "directory_counts": dict(sorted(Counter(f["path"].split("/")[0] if "/" in f["path"] else "(root)" for f in files).items())),
        "files": files,
        "findings": findings,
        "passed": not findings,
        "index_tree_sha": git("write-tree").decode().strip(),
        "git_status": git("status", "--short").decode("utf-8"),
        "scope": "index blob contents, not only working-tree files; heuristic scan, not proof against all secret formats",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("publication_audit/pre_commit.json"))
    args = parser.parse_args()
    result = audit()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["file_count", "total_bytes", "top_10", "directory_counts", "findings", "passed", "index_tree_sha"]}, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
