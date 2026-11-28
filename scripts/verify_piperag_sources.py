"""Check the actual image sources, without importing cached Python bytecode."""

import hashlib
import json
from pathlib import Path


def verify_sources(root: Path) -> list[str]:
    manifest = json.loads((root / "PROVENANCE.json").read_text(encoding="utf-8"))
    mismatched = []
    for name, record in manifest["files"].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest() != record["vendored_sha256"]:
            mismatched.append(name)
    return mismatched


if __name__ == "__main__":
    mismatched = verify_sources(Path(__file__).resolve().parent)
    if mismatched:
        raise SystemExit(f"PipeRAG image source mismatch: {', '.join(mismatched)}")
    print("PipeRAG image sources match PROVENANCE.json")
