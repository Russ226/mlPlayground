#!/usr/bin/env python3
"""
Parse the Guggenheim "Cubism" HTML page, extract each artwork's title and
artist, move the matching image out of the saved-page assets folder into the
``cubist`` folder renamed to ``{title}_by_{artist}`` (keeping the source
extension), and record a row in ``cubists.csv``.

Dedup: before moving an image, the script checks ``cubists.csv``. If a row
with a matching (title, artist) already exists, that artwork is skipped so the
image is not moved twice and the row is not duplicated.

Usage:
    python3 parse_guggenheim_cubist.py            # actually move files + write CSV
    python3 parse_guggenheim_cubist.py --dry-run  # preview only, change nothing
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
HTML_FILE = ART_DIR / "Cubism _ The Guggenheim Museums and Foundation.html"
ASSETS_DIR = ART_DIR / "Cubism _ The Guggenheim Museums and Foundation_files"
DEST_DIR = ART_DIR / "cubist"
CSV_FILE = ART_DIR / "cubists.csv"
CSV_COLUMNS = ["location", "title", "artist"]
# ---------------------------------------------------------------------------

ARTICLE_RE = re.compile(r"<article>.*?</article>", re.S)
# image src is a relative path into the assets folder
SRC_RE = re.compile(r'<img[^>]*src="([^"]*)"')
# artist is the h2, title is the h3 inside the header
ARTIST_RE = re.compile(r'<h2 class="heading-4">([^<]*)</h2>')
TITLE_RE = re.compile(r'<h3 class="heading-5">([^<]*)</h3>')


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


def load_existing_pairs() -> set:
    """Return the set of (title, artist) tuples already recorded in the CSV."""
    pairs = set()
    if CSV_FILE.exists():
        with CSV_FILE.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pairs.add(
                    (
                        (row.get("title") or "").strip(),
                        (row.get("artist") or "").strip(),
                    )
                )
    return pairs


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
    articles = ARTICLE_RE.findall(html_text)
    print(f"Found {len(articles)} articles in {HTML_FILE.name}")

    if not args.dry_run:
        DEST_DIR.mkdir(parents=True, exist_ok=True)

    existing_pairs = load_existing_pairs()
    new_rows = []
    moved = skipped = deduped = 0

    for i, art in enumerate(articles):
        s = SRC_RE.search(art)
        a = ARTIST_RE.search(art)
        t = TITLE_RE.search(art)
        if not (s and a and t):
            print(
                f"  [skip] article {i}: missing fields "
                f"(src={bool(s)}, artist={bool(a)}, title={bool(t)})"
            )
            skipped += 1
            continue

        title = clean(t.group(1))
        artist = clean(a.group(1))
        location = ""  # Guggenheim page has no location field
        src_name = s.group(1).split("/")[-1]
        src_path = ASSETS_DIR / src_name

        # Dedup: skip if this (title, artist) is already in the CSV.
        if (title, artist) in existing_pairs:
            print(f"  [dedup] {src_name}: '{title}' by {artist} already in CSV")
            deduped += 1
            continue

        if not src_path.exists():
            print(f"  [skip] article {i}: source image not found: {src_name}")
            skipped += 1
            continue

        base = f"{safe_filename(title)}_by_{safe_filename(artist)}"
        filename = base + src_path.suffix  # keep source extension (may be '')
        dest_path = unique_path(DEST_DIR, filename)

        if args.dry_run:
            print(f"  [dry] {src_name} -> {dest_path.name}")
        else:
            shutil.move(str(src_path), str(dest_path))
            print(f"  [ok]  {src_name} -> {dest_path.name}")
            moved += 1

        new_rows.append((location, title, artist))
        existing_pairs.add((title, artist))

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
            f"\n[dry-run] {len(articles) - skipped - deduped} would be moved, "
            f"{deduped} already in CSV, {len(new_rows)} new CSV rows. No changes made."
        )
    else:
        print(
            f"\nDone. Moved {moved} image(s), skipped {skipped}, "
            f"deduped {deduped}, added {len(new_rows)} CSV row(s). CSV: {CSV_FILE}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
