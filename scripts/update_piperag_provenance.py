"""Regenerate techniques/piperag/PROVENANCE.json and PATCHES.diff against an upstream checkout.

Usage:
    python scripts/update_piperag_provenance.py --upstream /path/to/piperag   # checkout at b6eb158

Fails if a vendored file differs from upstream without being registered in PATCHES below
(keep this table in sync with src/rag_benchmark/techniques/piperag/PATCHES.md).
Only the upstream parts of that folder are checked: UPSTREAM_DIRS and UPSTREAM_FILES.
The DiLLeMa glue modules and the RETRO checkpoint in data/model are not upstream files.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src" / "rag_benchmark" / "techniques" / "piperag"
COMMIT = "b6eb158"
PATCHES = {
    "qa/generate_answer_using_faiss.py": ["P1", "P8"],
    "qa/faiss_retrieval.py": ["P2"],
    "src/modeling_retro_inference.py": ["P3"],
    "inference/inference_client.py": ["P4"],
    "src/generate_retro_onnx.py": ["P5a"],
    "src/evaluation_perplexity_all.py": ["P6", "P7"],
    "inference/evaluate_rag_performance.py": ["P7"],
}
UPSTREAM_DIRS = ("src", "qa", "inference")
UPSTREAM_FILES = ("ATTRIBUTION.txt", "LICENSE", "NOTICE", "README.md", "data/model/README.md", "data/model/retro.json")


def upstream_files(root: Path) -> list[Path]:
    files = [p for d in UPSTREAM_DIRS for p in (root / d).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts]
    return sorted(files + [root / rel for rel in UPSTREAM_FILES])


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
    for path in upstream_files(VENDOR):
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
