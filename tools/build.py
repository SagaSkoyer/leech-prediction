"""Build the installable add-on: dist/AnkiLeechManagerSaga.ankiaddon

An .ankiaddon file is a plain zip of the add-on folder's *contents* -- no
wrapping directory, or Anki rejects it. Run it with no arguments:

    python tools/build.py

What is left out, and why:

``training/``
    the numpy training scripts, their datasets and a copy of a collection.
    Hundreds of megabytes, and nothing in it runs inside Anki.
``user_files/cache.db``
    one person's prediction cache. It is rebuilt on first use.
``user_files/model_*.json``, ``user_files/linear_*.json``
    the ablation and alternative fits. Only ``linear.json`` is served, and
    ``model.json`` ships so the commented-out RWKV path has its weights if
    anyone switches it back on.
``meta.json``
    Anki writes it on install; shipping one would overwrite the user's own
    config and version state.
``__pycache__``, ``*.log``, ``safe_mode.txt``
    build and debug droppings.

The zip is written with fixed timestamps, so the same source always produces
a byte-identical file and a rebuild that changes nothing shows as unchanged.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
DIST = os.path.join(ROOT, "dist")
NAME = "AnkiLeechManagerSaga.ankiaddon"

# Matched against the path relative to src/, with forward slashes.
EXCLUDE = (
    "training/*",
    "training",
    "meta.json",
    "user_files/cache.db",
    "user_files/model_*.json",
    "user_files/linear_*.json",
    "*/__pycache__/*",
    "__pycache__/*",
    "*.pyc",
    "*.log",
    "safe_mode.txt",
    ".DS_Store",
)

# Without these the add-on cannot work, so a build that somehow drops one
# should fail loudly rather than ship.
REQUIRED = (
    "__init__.py",
    "manifest.json",
    "config.json",
    "leechrwkv/column.py",
    "leechrwkv/ifr.py",
    "leechrwkv/predictor.py",
    "user_files/linear.json",
)


def excluded(rel):
    return any(fnmatch.fnmatch(rel, pat) for pat in EXCLUDE)


def gather():
    """Every file to ship, as paths relative to src/, sorted."""
    found = []
    for base, dirs, files in os.walk(SRC):
        rel_base = os.path.relpath(base, SRC).replace("\\", "/")
        if rel_base == ".":
            rel_base = ""
        # Prune excluded directories so we never walk into 200 MB of pickles.
        dirs[:] = [d for d in sorted(dirs)
                   if not excluded(f"{rel_base}/{d}".lstrip("/"))]
        for f in sorted(files):
            rel = f"{rel_base}/{f}".lstrip("/")
            if not excluded(rel):
                found.append(rel)
    return sorted(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DIST, NAME))
    args = ap.parse_args()

    if not os.path.isdir(SRC):
        sys.exit(f"no src/ directory at {SRC}")

    files = gather()
    missing = [r for r in REQUIRED if r not in files]
    if missing:
        sys.exit("refusing to build, these are missing from src/: "
                 + ", ".join(missing))

    # The name the user will see in Tools > Add-ons, for the build log.
    with open(os.path.join(SRC, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=9) as z:
        for rel in files:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(os.path.join(SRC, rel), "rb") as fh:
                z.writestr(info, fh.read())

    size = os.path.getsize(args.out)
    with open(args.out, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()

    print(f"{manifest.get('name')}")
    print(f"  {len(files)} files -> {args.out}")
    print(f"  {size / 1024:.0f} KiB")
    print(f"  sha256 {digest}")
    for rel in files:
        print(f"    {rel}")


if __name__ == "__main__":
    main()
