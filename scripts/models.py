#!/usr/bin/env python3
"""Install pinned model packs without replacing local edits. Python 3.9+."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKS = json.loads(Path(__file__).with_suffix(".json").read_text())
URL = "https://github.com/tswic-highdesert/world-engine/releases/download/models-v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def install(name, local):
    pack = PACKS[name]
    missing = []
    for entry, expected in pack["files"].items():
        target = ROOT / entry
        if not target.resolve().is_relative_to(ROOT / "assets") or target.is_symlink():
            raise ValueError(f"Unsafe destination: {entry}")
        if not target.exists():
            missing.append(entry)
        elif digest(target) != expected:
            raise ValueError(f"Local file differs: {entry}. Move it aside before reinstalling.")

    if missing:
        filename = name + ".zip"
        print(f"Installing {filename} ({pack['bytes'] / 1e6:.1f} MB)", flush=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp)
            archive = (local or stage) / filename
            if not local:
                with urllib.request.urlopen(f"{URL}/{filename}", timeout=90) as src:
                    with archive.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
            if digest(archive) != pack["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {filename}. Retry with a fresh copy.")
            with zipfile.ZipFile(archive) as z:
                for entry in missing:
                    path = stage / entry
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(entry) as src, path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if digest(path) != pack["files"][entry]:
                        raise ValueError(f"SHA-256 mismatch for {entry}")
            for entry in missing:
                target = ROOT / entry
                target.parent.mkdir(parents=True, exist_ok=True)
                # Publish each verified file only if it still doesn't exist.
                os.link(stage / entry, target)

    if name == "trees":
        layout = ROOT / "assets/world-props.json"
        if not layout.exists():
            with layout.open("xb") as dst:
                dst.write((ROOT / "assets/world-props.example.json").read_bytes())
    print(f"{name}: {len(pack['files'])} files verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packs", nargs="*", help="Pack names, or all for the entire library")
    parser.add_argument("--from-dir", type=Path, help="Use previously downloaded ZIPs")
    parser.add_argument("--list", action="store_true", help="Show pack names and download sizes")
    args = parser.parse_args()
    if args.list or not args.packs:
        for name, meta in PACKS.items():
            print(f"{name:18} {meta['bytes'] / 1e6:6.1f} MB")
        return
    selected = list(PACKS) if args.packs == ["all"] else args.packs
    for name in selected:
        if name not in PACKS:
            parser.error(f"Unknown pack {name}. Use --list to see available packs.")
    try:
        for name in selected:
            install(name, args.from_dir)
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as error:
        parser.exit(1, f"Installation stopped: {error}\n")


if __name__ == "__main__":
    main()
