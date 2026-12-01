"""Dump per-deck metadata that only the anki library can read.

Deck options live in a protobuf blob in ``deck_config``, so desired retention
and the leech threshold are not reachable from plain sqlite. Run this with
Anki's own interpreter, then feed the JSON to build_dataset.py, which runs
under a Python that has numpy:

    "<anki venv>/Scripts/python.exe" training/export_deck_meta.py \
        --collection training/col_copy.anki2 --out training/deck_meta.json
"""

from __future__ import annotations

import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from anki.collection import Collection

    col = Collection(args.collection)
    try:
        retention = {}
        leech_fails = {}
        preset = {}
        for d in col.decks.all_names_and_ids():
            try:
                conf = col.decks.config_dict_for_deck_id(d.id)
            except Exception:
                continue
            retention[str(d.id)] = float(conf.get("desiredRetention") or 0.9)
            leech_fails[str(d.id)] = int(
                (conf.get("lapse") or {}).get("leechFails") or 8)
            preset[str(d.id)] = int(conf.get("id") or 0)
        payload = dict(retention=retention, leech_fails=leech_fails,
                       preset=preset)
    finally:
        col.close()

    with open(args.out, "w", encoding="utf8") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {args.out}: {len(payload['retention'])} decks")


if __name__ == "__main__":
    main()
