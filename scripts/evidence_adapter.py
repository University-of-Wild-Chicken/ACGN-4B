#!/usr/bin/env python3
"""Locate and verify an exact previously trained LoRA adapter under an external archive."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    index = Path(__file__).resolve().parents[1] / "evidence/adapter-index.json"
    entries = json.loads(index.read_text())["adapters"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("arm", choices=sorted(entries))
    args = parser.parse_args()
    record = entries[args.arm]
    directory = args.archive.resolve() / record["directory"]
    for name, expected in record["files"].items():
        f = directory / name
        if not f.is_file() or f.stat().st_size != expected["bytes"]:
            parser.exit(1, f"Missing file or incorrect byte length: {f}\n")
        digest = hashlib.sha256()
        with f.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected["sha256"]:
            parser.exit(1, f"SHA-256 mismatch: {f}\n")
    print(directory)


if __name__ == "__main__":
    main()
