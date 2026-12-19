#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the identity of an already-extracted input tree. Does not extract or copy game files."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

FILES = ("sys/main.dol", "sys/boot.bin", "sys/bi2.bin", "sys/fst.bin")
SCHEMA = 1

def stamp(root: Path) -> dict:
    files = root / "files"
    sys_dir = root / "sys"
    if root.is_symlink() or files.is_symlink() or sys_dir.is_symlink():
        raise ValueError("Select a local extracted tree, not a symbolic link.")
    if not files.is_dir() or not any(files.iterdir()):
        raise ValueError("Missing or empty files folder in the extracted tree.")
    result = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or invalid extracted file: {name}")
        with path.open("rb") as source:
            result[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return {"schema": SCHEMA, "sha256": result}

def check(root: Path, expected: dict) -> None:
    if not isinstance(expected, dict) or expected.get("schema") != SCHEMA:
        raise ValueError("Unsupported local content stamp.")
    hashes = expected.get("sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(FILES):
        raise ValueError("The local stamp is missing a required identity file.")
    current = stamp(root)["sha256"]
    different = [name for name, digest in current.items() if hashes[name] != digest]
    if different:
        raise ValueError("Extracted files do not match this build: " + ", ".join(different))

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Existing extracted folder containing sys/ and files/")
    parser.add_argument("--check", type=Path, help="Compare with the stamp recorded at local build time")
    args = parser.parse_args()
    try:
        if args.check is not None:
            check(args.root, json.loads(args.check.read_text()))
            print("Extracted program and boot files match the local build stamp.")
        else:
            print(json.dumps(stamp(args.root), indent=2, sort_keys=True))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
