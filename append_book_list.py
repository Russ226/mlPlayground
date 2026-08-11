#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

BOOK_EXTENSIONS = {
    ".pdf",
    ".epub",
    ".mobi",
    ".azw",
    ".azw3",
    ".djvu",
    ".fb2",
    ".cbr",
    ".cbz",
}


def path_key(path: str | Path, base_dir: Path | None = None) -> str:
    """Create a comparable absolute path without resolving symlinks."""
    path = Path(path).expanduser()

    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path

    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def load_existing_paths(csv_path: Path) -> set[str]:
    existing = set()

    if not csv_path.exists():
        return existing

    with csv_path.open("r", encoding="utf-8-sig", errors="surrogateescape", newline="") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                existing.add(path_key(row[0].strip(), csv_path.parent))

    return existing


def find_new_books(root_dir: Path, existing: set[str]) -> list[Path]:
    new_books = []

    for current_dir, _, filenames in os.walk(
        root_dir,
        followlinks=False,
        onerror=lambda err: print(f"Warning: cannot read {err.filename}: {err}"),
    ):
        for filename in filenames:
            full_path = Path(current_dir) / filename

            if full_path.suffix.lower() not in BOOK_EXTENSIONS:
                continue

            if path_key(full_path) not in existing:
                new_books.append(full_path)

    return sorted(new_books, key=lambda p: str(p).casefold())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recursively add previously unlisted book file paths to a CSV."
    )
    parser.add_argument("directory", type=Path, help="Directory to scan recursively")
    parser.add_argument("csv_file", type=Path, help="Existing CSV file to update")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show new paths but do not modify the CSV",
    )
    args = parser.parse_args()

    root_dir = args.directory.expanduser()
    csv_path = args.csv_file.expanduser()

    if not root_dir.is_dir():
        parser.error(f"Not a directory: {root_dir}")

    existing = load_existing_paths(csv_path)
    new_books = find_new_books(root_dir, existing)

    if not new_books:
        print("No new book files found.")
        return

    print(f"Found {len(new_books)} new book file(s):")
    for book in new_books:
        print(book)

    if args.dry_run:
        print("\nDry run: CSV was not changed.")
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for book in new_books:
            writer.writerow([str(book)])

    print(f"\nAppended {len(new_books)} path(s) to {csv_path}")


if __name__ == "__main__":
    main()

#python append_book_list.py
#python append_book_list.py /media/russ/Shit/Books /home/russ/Desktop/bookList.csv
#python append_book_list.py /media/russ/Shit/des_books /home/russ/Desktop/bookList.csv