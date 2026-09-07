#!/usr/bin/env python3
"""
Scrape the complete works of Caspar David Friedrich from
https://www.caspardavidfriedrich.org/the-complete-works.html (pages 1-22,
sorted by popularity, 261 paintings) and download every painting image.

How it works
------------
1. Fetch each listing page (1..22) and parse the painting cards. Each card
   is an anchor like:

       <a href="/Monastery-Graveyard-In-The-Snow.html" ...>
           <img ... src="/api/img/caspar-david-friedrich/paintingsL/71698/
                monastery-graveyard-in-the-sno.jpg?w=900&amp;q=60&amp;v=3"/>
           <p ...>Monastery Graveyard In The Snow</p>
       </a>

2. For each painting, download the image from the site's image API. The
   ``w`` query param is a max-width cap, so we request ``w=1600&q=85`` to
   get the highest resolution the server offers (it serves the native
   resolution up to that cap).

3. Save images to ``cd_friedrich_dataset/images`` named after the artwork
   slug (e.g. ``Monastery-Graveyard-In-The-Snow.jpg``) and record a row in
   ``cd_friedrich_dataset/manifest.csv``.

Politeness
----------
- A single shared session with a descriptive User-Agent.
- A randomized 1-2 s pause between every request.
- 3 retries with exponential backoff (2 s, 4 s, 8 s) on failure.
- 30 s timeout per request.
- Resume-safe: images that already exist on disk are skipped.

Usage:
    python3 scrape_cdf_complete_works.py              # scrape pages 1-22
    python3 scrape_cdf_complete_works.py --dry-run    # list, don't download
    python3 scrape_cdf_complete_works.py --start-page 5 --end-page 5
    python3 scrape_cdf_complete_works.py --limit 5    # stop after 5 images
"""

import argparse
import csv
import html
import random
import re
import sys
import time
from pathlib import Path

import requests

# --- Configuration --------------------------------------------------------
BASE_URL = "https://www.caspardavidfriedrich.org"
LISTING_URL = f"{BASE_URL}/the-complete-works.html"
FIRST_PAGE = 1
LAST_PAGE = 22

DATASET_DIR = Path("/home/russ/Desktop/art_training/cd_friedrich_dataset")
IMAGE_DIR = DATASET_DIR / "images"
CSV_FILE = DATASET_DIR / "manifest.csv"
CSV_COLUMNS = ["title", "slug", "image_url", "filename", "page"]

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 "
    "cdf-dataset-scraper/1.0 (personal research; public-domain images)"
)
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0  # seconds; doubles each retry
DELAY_RANGE = (1.0, 2.0)  # randomized pause between requests, seconds

# Request the largest rendition the image API will serve.
IMAGE_QUERY = "w=1600&q=85&v=3"

# One painting card: anchor (class "group block text-center") -> img (src)
# -> title paragraph. The class requirement keeps the regex from matching the
# site's navigation links, which also point at .html pages.
CARD_RE = re.compile(
    r'<a href="/([^"]+\.html)" class="group block text-center"[^>]*>'
    r'.*?<img[^>]*src="([^"]+)"[^>]*/>'
    r'.*?<p[^>]*>([^<]*)</p>'
    r'</a>',
    re.S,
)
# ---------------------------------------------------------------------------


def polite_sleep() -> None:
    time.sleep(random.uniform(*DELAY_RANGE))


def fetch(session: requests.Session, url: str, what: str) -> requests.Response | None:
    """GET ``url`` with retries + exponential backoff. Returns None on failure."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                return resp
            print(f"  [warn] {what}: HTTP {resp.status_code} (attempt {attempt})")
        except requests.RequestException as exc:
            print(f"  [warn] {what}: {exc.__class__.__name__} (attempt {attempt})")
        if attempt < MAX_RETRIES:
            wait = RETRY_BACKOFF * (2 ** (attempt - 1))
            print(f"         retrying in {wait:.0f}s ...")
            time.sleep(wait)
    print(f"  [fail] {what}: giving up after {MAX_RETRIES} attempts")
    return None


def parse_cards(page_html: str) -> list[tuple[str, str, str]]:
    """Return (slug, image_path, title) for every painting card on the page.

    ``slug`` is the artwork page path without the ``.html`` suffix, e.g.
    ``Monastery-Graveyard-In-The-Snow``.
    """
    cards = []
    for slug, src, title in CARD_RE.findall(page_html):
        slug = slug[:-5] if slug.endswith(".html") else slug
        src = html.unescape(src)
        title = html.unescape(title).strip()
        cards.append((slug, src, title))
    return cards


def image_url_for(src: str) -> str:
    """Build the full-resolution image URL from a card's relative src."""
    path = src.split("?", 1)[0]
    return f"{BASE_URL}{path}?{IMAGE_QUERY}"


def safe_filename(slug: str, src: str) -> str:
    """Name the file after the artwork slug, keeping the source extension."""
    ext = Path(src.split("?", 1)[0]).suffix.lower() or ".jpg"
    return f"{slug}{ext}"


def load_existing_rows() -> set[tuple[str, str]]:
    """Return the set of (slug, filename) tuples already in the manifest."""
    rows = set()
    if CSV_FILE.exists():
        with CSV_FILE.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.add(
                    (
                        (row.get("slug") or "").strip(),
                        (row.get("filename") or "").strip(),
                    )
                )
    return set(rows)


def append_manifest(rows: list[dict]) -> None:
    needs_header = (not CSV_FILE.exists()) or CSV_FILE.stat().st_size == 0
    with CSV_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse listing pages and print the plan; download nothing.")
    parser.add_argument("--start-page", type=int, default=FIRST_PAGE,
                        help=f"First listing page to scrape (default {FIRST_PAGE}).")
    parser.add_argument("--end-page", type=int, default=LAST_PAGE,
                        help=f"Last listing page to scrape (default {LAST_PAGE}).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Stop after downloading this many images (0 = no limit).")
    args = parser.parse_args()

    if not (FIRST_PAGE <= args.start_page <= args.end_page <= LAST_PAGE):
        print(f"ERROR: bad page range {args.start_page}-{args.end_page} "
              f"(valid {FIRST_PAGE}-{LAST_PAGE})", file=sys.stderr)
        return 1

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    # --- Phase 1: collect paintings from the listing pages -----------------
    paintings: list[tuple[str, str, str, int]] = []  # (slug, src, title, page)
    seen: set[str] = set()

    for page in range(args.start_page, args.end_page + 1):
        url = f"{LISTING_URL}?page={page}&q=&sort=popularity"
        print(f"[page {page}/{LAST_PAGE}] {url}")
        resp = fetch(session, url, f"listing page {page}")
        if resp is None:
            print(f"  [skip] could not fetch listing page {page}")
            continue
        cards = parse_cards(resp.text)
        if not cards:
            print(f"  [warn] no painting cards found on page {page}")
        for slug, src, title in cards:
            if slug in seen:
                continue
            seen.add(slug)
            paintings.append((slug, src, title, page))
        print(f"  {len(cards)} paintings on this page "
              f"({len(paintings)} total so far)")
        if page < args.end_page:
            polite_sleep()

    if not paintings:
        print("ERROR: no paintings found; aborting.", file=sys.stderr)
        return 1

    print(f"\nCollected {len(paintings)} unique paintings.\n")

    if args.dry_run:
        for slug, src, title, page in paintings[:20]:
            print(f"  [dry] p{page:>2}  {safe_filename(slug, src):<55} {title}")
        if len(paintings) > 20:
            print(f"  ... and {len(paintings) - 20} more")
        print(f"\n[dry-run] {len(paintings)} images would be downloaded "
              f"to {IMAGE_DIR}. No changes made.")
        return 0

    # --- Phase 2: download the images --------------------------------------
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    existing_rows = load_existing_rows()
    new_rows: list[dict] = []
    downloaded = skipped = failed = 0

    for i, (slug, src, title, page) in enumerate(paintings, 1):
        filename = safe_filename(slug, src)
        dest = IMAGE_DIR / filename
        url = image_url_for(src)

        if dest.exists() and dest.stat().st_size > 0:
            print(f"[{i}/{len(paintings)}] [skip] {filename} (already exists)")
            skipped += 1
        else:
            print(f"[{i}/{len(paintings)}] {filename}")
            resp = fetch(session, url, f"image {filename}")
            if resp is None:
                failed += 1
                continue
            # Write atomically so a partial download never looks complete.
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.rename(dest)
            downloaded += 1
            polite_sleep()

        row = {
            "title": title,
            "slug": slug,
            "image_url": url,
            "filename": filename,
            "page": page,
        }
        if (slug, filename) not in existing_rows:
            new_rows.append(row)
            existing_rows.add((slug, filename))

        if args.limit and downloaded >= args.limit:
            print(f"\nReached --limit {args.limit}; stopping.")
            break

    if new_rows:
        append_manifest(new_rows)

    print(f"\nDone. Downloaded {downloaded}, skipped {skipped}, "
          f"failed {failed}. Manifest rows added: {len(new_rows)}.")
    print(f"Images: {IMAGE_DIR}")
    print(f"Manifest: {CSV_FILE}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
