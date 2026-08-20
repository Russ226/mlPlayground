#!/usr/bin/env python3
"""
Parse the Met "Lauder Cubist Collection" HTML page, extract each artwork's
title, artist, and location, move the matching image out of the saved-page
assets folder into the ``cubist`` folder renamed to ``{title}_by_{artist}``
(keeping the source extension), and record a row in ``cubists.csv``.

Usage:
    python3 parse_met_cubist.py            # actually move files + write CSV
    python3 parse_met_cubist.py --dry-run  # preview only, change nothing
"""

import argparse
import csv
import html
import re
import shutil
import sys
from pathlib import Path

# --- Configuration --------------------------------------------------------
ART_DIR = Path("/home/russ/Desktop/art_training")
HTML_FILE = ART_DIR / (
    "The Leonard A. Lauder Cubist Collection at The Met - "
    "The Metropolitan Museum of Art.html"
)
ASSETS_DIR = ART_DIR / (
    "The Leonard A. Lauder Cubist Collection at The Met - "
    "The Metropolitan Museum of Art_files"
)
DEST_DIR = ART_DIR / "cubist"
CSV_FILE = ART_DIR / "cubists.csv"
CSV_COLUMNS = ["location", "title", "artist"]
# ---------------------------------------------------------------------------

FIGURE_RE = re.compile(
    r'<figure class="collection-object-module[^"]*"[^>]*>.*?</figure>', re.S
)
# title lives in the __link anchor's title attribute
TITLE_RE = re.compile(r'<a class="[^"]*__link"[^>]*title="([^"]*)"')
# artist is the first div inside __culture; location is the next <div><div>..
BODY_RE = re.compile(
    r'__culture"><div>([^<]*)</div></div>\s*<div>\s*<div>([^<]*)</div>'
)
# image src is a relative path into the assets folder
SRC_RE = re.compile(r'<img[^>]*src="([^"]*)"')


def clean(text: str) -> str:
    """Unescape HTML entities and collapse whitespace."""
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def safe_filename(name: str) -> str:
    """Make a string safe to use as a single filename component."""
    name = name.replace("/", "_").replace("\\", "_")
    name = name.replace('"', "'")
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)  # drop control chars
    return name.strip()


def unique_path(dest_dir: Path, filename: str) -> Path:
    """Return a non-colliding path in dest_dir, appending _2, _3, ... if needed."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem, _, suffix = filename.rpartition(".")
    if not stem:  # no extension
        stem, suffix = filename, ""
    n = 2
    while True:
        candidate = dest_dir / f"{stem}_{n}.{suffix}" if suffix else dest_dir / f"{stem}_{n}"
        if not candidate.exists():
            return candidate
        n += 1


def load_existing_rows() -> set:
    """Return the set of (location, title, artist) tuples already in the CSV."""
    rows = set()
    if CSV_FILE.exists():
        with CSV_FILE.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.add(
                    (
                        (row.get("location") or "").strip(),
                        (row.get("title") or "").strip(),
                        (row.get("artist") or "").strip(),
                    )
                )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the mapping without moving files or writing the CSV.",
    )
    args = parser.parse_args()

    if not HTML_FILE.exists():
        print(f"ERROR: HTML file not found: {HTML_FILE}", file=sys.stderr)
        return 1
    if not ASSETS_DIR.exists():
        print(f"ERROR: assets folder not found: {ASSETS_DIR}", file=sys.stderr)
        return 1

    html_text = HTML_FILE.read_text(encoding="utf-8")
    figures = FIGURE_RE.findall(html_text)
    print(f"Found {len(figures)} figures in {HTML_FILE.name}")

    if not args.dry_run:
        DEST_DIR.mkdir(parents=True, exist_ok=True)

    existing_rows = load_existing_rows()
    new_rows = []
    moved = skipped = 0

    for i, fig in enumerate(figures):
        t = TITLE_RE.search(fig)
        b = BODY_RE.search(fig)
        s = SRC_RE.search(fig)
        if not (t and b and s):
            print(
                f"  [skip] figure {i}: missing fields "
                f"(title={bool(t)}, body={bool(b)}, src={bool(s)})"
            )
            skipped += 1
            continue

        dest_path = unique_path(DEST_DIR, filename)
        title = clean(t.group(1))
        artist = clean(b.group(1))
        location = dest_path.name
        src_name = s.group(1).split("/")[-1]
        src_path = ASSETS_DIR / src_name

        if not src_path.exists():
            print(f"  [skip] figure {i}: source image not found: {src_name}")
            skipped += 1
            continue

        base = f"{safe_filename(title)}_by_{safe_filename(artist)}"
        filename = base + src_path.suffix  # keep source extension (may be '')

        if args.dry_run:
            print(f"  [dry] {src_name} -> {dest_path.name}")
        else:
            shutil.move(str(src_path), str(dest_path))
            print(f"  [ok]  {src_name} -> {dest_path.name}")
            moved += 1

        row = (location, title, artist)
        if row not in existing_rows:
            new_rows.append(row)
            existing_rows.add(row)

    if not args.dry_run:
        # Ensure the CSV exists with a header, then append any new rows.
        needs_header = (not CSV_FILE.exists()) or (CSV_FILE.stat().st_size == 0)
        if needs_header:
            with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)
        if new_rows:
            with CSV_FILE.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(new_rows)

    if args.dry_run:
        print(
            f"\n[dry-run] {len(figures) - skipped} would be moved, "
            f"{len(new_rows)} new CSV rows. No changes made."
        )
    else:
        print(
            f"\nDone. Moved {moved} image(s), skipped {skipped}, "
            f"added {len(new_rows)} CSV row(s). CSV: {CSV_FILE}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
