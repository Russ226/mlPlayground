#!/usr/bin/env python3
"""
Fix the ``location`` column in ``cubists.csv`` so it points at the real image
files.

Every image in the cubist folder is named  ``{title}_by_{artist}.ext``
(e.g.  ``Three Nudes_by_Pablo Picasso.jpg``).  This script matches each CSV row
to its file and rewrites the location column with the file's full path.

Matching notes (the files were not named perfectly):
  * straight double quotes in a title became single quotes in the filename
    (curly quotes were left untouched)  ->  we normalise ``"`` to ``'``
  * duplicate titles got a ``_2`` / ``_3`` suffix  ->  stripped before matching
  * one file has no extension and one is ``.png``  ->  handled by extension list
  * one CSV row is malformed (an unquoted comma in the title)  ->  a fallback
    that re-reads the last two fields as (title, artist) recovers it

Usage:
    python3 fixed_loc_column.py            # rewrite cubists.csv in place
    python3 fixed_loc_column.py --dry-run  # preview only, change nothing
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

# --- Configuration ---------------------------------------------------------
CSV_PATH = Path("/home/russ/Desktop/art_training/cubists.csv")
IMG_DIR = Path("/home/russ/Desktop/art_training/cubist")
# ---------------------------------------------------------------------------

# Extensions we treat as images. Anything else (e.g. the stray .csv) is ignored.
IMG_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".svg"}


def normalize(s: str) -> str:
    """Normalise a title/artist for filename matching.

    Straight double quotes become single quotes (that is how the files were
    named); curly quotes and everything else are left untouched.
    """
    return s.replace('"', "'").strip()


def get_stem(filename: str) -> str:
    """Return the filename without a known image extension (if it has one)."""
    lower = filename.lower()
    for ext in IMG_EXTS:
        if lower.endswith(ext):
            return filename[: -len(ext)]
    return filename  # no known image extension -> whole name is the stem


def strip_dedup_suffix(stem: str) -> str:
    """Remove a trailing ``_2`` / ``_3`` ... dedup suffix added for duplicates."""
    return re.sub(r"_\d+$", "", stem)


def split_stem(stem: str):
    """Split a file stem into ``(title, artist)`` on the last ``_by_``."""
    idx = stem.rfind("_by_")
    if idx == -1:
        return stem, ""
    return stem[:idx], stem[idx + 4 :]


def collect_files(img_dir: Path):
    """Return ``{(title, artist): [Path, ...]}`` for every image in img_dir."""
    file_map = defaultdict(list)
    for p in sorted(img_dir.iterdir()):
        if not p.is_file():
            continue
        stem = get_stem(p.name)
        title, artist = split_stem(strip_dedup_suffix(stem))
        if not artist:  # no ``_by_`` -> not one of our images (e.g. a .csv)
            continue
        file_map[(normalize(title), normalize(artist))].append(p)
    return file_map


def match_row(row, file_map):
    """Return the Path for a CSV row, or None if nothing matches."""
    title = row[1].strip() if len(row) > 1 else ""
    artist = row[2].strip() if len(row) > 2 else ""
    key = (normalize(title), normalize(artist))
    if file_map.get(key):
        return file_map[key].pop(0)

    # Fallback for malformed rows (unquoted comma in the title): the real
    # (title, artist) are the last two fields, or the middle fields joined
    # with "; " (the file name uses a semicolon where the CSV had a comma).
    if len(row) >= 4:
        candidates = [
            (row[-2], row[-1]),
            ("; ".join(f.strip() for f in row[1:-1]), row[-1]),
        ]
        for t, a in candidates:
            key2 = (normalize(t), normalize(a))
            if file_map.get(key2):
                return file_map[key2].pop(0)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Point the location column in cubists.csv at the real image files."
    )
    parser.add_argument("--dry-run", action="store_true", help="preview only, change nothing")
    args = parser.parse_args()

    if not IMG_DIR.is_dir():
        print(f"error: image dir not found: {IMG_DIR}", file=sys.stderr)
        return 1
    if not CSV_PATH.is_file():
        print(f"error: csv not found: {CSV_PATH}", file=sys.stderr)
        return 1

    file_map = collect_files(IMG_DIR)
    total_files = sum(len(v) for v in file_map.values())

    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]

    out_rows = [header]
    matched = 0
    unmatched_rows = []
    for row in data:
        if not row or all(not c.strip() for c in row):
            out_rows.append(row)
            continue
        path = match_row(row, file_map)
        if path is not None:
            row[0] = str(path)
            matched += 1
        else:
            unmatched_rows.append(row)
        out_rows.append(row)

    leftover = [p for paths in file_map.values() for p in paths]

    # --- report -------------------------------------------------------------
    print(f"rows: {len(data)}   matched: {matched}   unmatched: {len(unmatched_rows)}")
    print(f"image files: {total_files}   leftover: {len(leftover)}")
    if unmatched_rows:
        print("\nunmatched rows:")
        for r in unmatched_rows:
            print("   ", r)
    if leftover:
        print("\nunmatched files:")
        for p in leftover:
            print("   ", p.name)

    if args.dry_run:
        print("\n[dry-run] no changes written")
        return 0

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out_rows)
    print(f"\nwrote {CSV_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
