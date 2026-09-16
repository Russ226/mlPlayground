"""
Scrape painting images + captions from a locally saved Met Museum essay page
(e.g. /home/russ/Desktop/art_training/Fauvism.html) into a dataset directory.

Output layout:
    fauvism_dataset/images/<painting_name>_by_<author>.<ext>

Title/author come from each <figure class="collection-object ..."> block.
"""

import html as htmllib
import re
import shutil
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup

HTML_PATH = Path("/home/russ/Desktop/art_training/Fauvism.html")
FILES_DIR = HTML_PATH.parent / (HTML_PATH.stem + "_files")
OUT_DIR = Path(__file__).resolve().parent / "fauvism_dataset" / "images"


def slugify(text: str) -> str:
    """Normalize text to a filesystem-safe slug: 'Fishing Boats, Collioure' -> 'fishing_boats_collioure'."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "untitled"


def dedupe(path: Path) -> Path:
    """Avoid overwriting files with the same name by appending _2, _3, ..."""
    if not path.exists():
        return path
    i = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def resolve_image_src(src: str) -> Path | None:
    """Map a saved-page src like './Fauvism_files/restricted(3)' to the local file."""
    if not src:
        return None
    parsed = urlparse(src)
    if parsed.scheme in ("http", "https"):
        # Remote URL: use the last path segment inside Fauvism_files (offline save layout).
        candidate = FILES_DIR / Path(parsed.path).name
    else:
        candidate = (HTML_PATH.parent / src).resolve()
    if candidate.is_file():
        return candidate
    return None


def main() -> None:
    soup = BeautifulSoup(HTML_PATH.read_text(encoding="utf-8", errors="replace"), "html.parser")
    figures = soup.find_all("figure", class_=re.compile(r"collection-object"))
    print(f"Found {len(figures)} collection objects")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    saved = 0
    for fig in figures:
        img = fig.find("img")
        if img is None:
            continue

        # Painting title: from caption title span, else img alt / link title
        title_el = fig.select_one(".collection-object-module-scss-module__Nwu2FW__title span")
        title = (title_el.get_text(strip=True) if title_el else img.get("alt", "")).strip()
        title = htmllib.unescape(title)

        # Author: first div inside the culture/body block, else parsed from alt text
        author_el = fig.select_one("figcaption .collection-object-module-scss-module__Ytp5aq__culture div")
        if author_el:
            author = author_el.get_text(strip=True)
        else:
            alt_parts = [p.strip() for p in img.get("alt", "").split(",")]
            author = alt_parts[1] if len(alt_parts) > 1 else "unknown"
        author = htmllib.unescape(author)

        src_file = resolve_image_src(img.get("src", ""))
        if src_file is None:
            print(f"  !! local image not found for: {title} (src={img.get('src')})")
            continue

        ext = src_file.suffix.lower() or ".jpg"  # saved-page files often lack extensions
        name = f"{slugify(title)}_by_{slugify(author)}{ext}"
        dest = dedupe(OUT_DIR / name)
        shutil.copy2(src_file, dest)
        saved += 1
        print(f"  ✔ {src_file.name} -> {dest.name}")

    print(f"Saved {saved}/{len(figures)} images to {OUT_DIR}")


if __name__ == "__main__":
    main()
