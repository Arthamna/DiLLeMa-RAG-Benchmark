"""Regenerate third_party/piperag/PROVENANCE.json and PATCHES.diff against an upstream checkout.

Usage:
    python scripts/update_piperag_provenance.py --upstream /path/to/piperag   # checkout at b6eb158

Fails if a vendored file differs from upstream without being registered in PATCHES below
(keep this table in sync with third_party/piperag/PATCHES.md).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "piperag"
COMMIT = "b6eb158"
PATCHES = {
    "qa/generate_answer_using_faiss.py": ["P1"],
    "qa/faiss_retrieval.py": ["P2"],
    "src/modeling_retro_inference.py": ["P3"],
    "inference/inference_client.py": ["P4"],
    "src/generate_retro_onnx.py": ["P5a"],
    "src/evaluation_perplexity_all.py": ["P6"],
}
SKIP = {"PROVENANCE.json", "PATCHES.md", "PATCHES.diff", "UPSTREAM_COMMIT"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def text(path: Path) -> list[str]:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n").splitlines(True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    head = subprocess.run(["git", "-C", str(args.upstream), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    if not head.startswith(COMMIT):
        raise SystemExit(f"Upstream checkout is at {head}, expected {COMMIT}")
    files, diff = {}, []
    for path in sorted(p for p in VENDOR.rglob("*") if p.is_file() and p.name not in SKIP and "__pycache__" not in p.parts):
        rel = path.relative_to(VENDOR).as_posix()
        upstream = args.upstream / rel
        entry = {
            "upstream_sha256": digest(upstream) if upstream.is_file() else None,
            "vendored_sha256": digest(path),
            "patches": PATCHES.get(rel, []),
        }
        changed = entry["upstream_sha256"] != entry["vendored_sha256"]
        if changed != bool(entry["patches"]):
            raise SystemExit(f"{rel}: changed={changed} but registered patches={entry['patches']}")
        if changed:
            before = text(upstream) if upstream.is_file() else []
            diff += difflib.unified_diff(before, text(path), f"upstream/{rel}", f"vendored/{rel}")
        files[rel] = entry
    (VENDOR / "PROVENANCE.json").write_text(json.dumps({
        "upstream": "https://github.com/amazon-science/piperag",
        "commit": COMMIT,
        "hash": "sha256 of file bytes with CRLF normalized to LF",
        "files": files,
    }, indent=2) + "\n", encoding="utf-8")
    (VENDOR / "PATCHES.diff").write_text("".join(diff), encoding="utf-8")
    print(f"{len(files)} files, {sum(bool(v['patches']) for v in files.values())} patched")


if __name__ == "__main__":
    main()
