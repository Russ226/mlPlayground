#!/usr/bin/env python3
"""
Fix missing file extensions in the cubist image folder.

Finds every file in TARGET_DIR that has no extension, detects its real type
from magic bytes (falling back to a content sniff for text-based formats),
and renames it by appending the correct extension.

Usage:
    python3 fix_ext.py            # rename files in place
    python3 fix_ext.py --dry-run  # preview only, change nothing
"""

import argparse
import sys
from pathlib import Path

# --- Configuration --------------------------------------------------------
TARGET_DIR = Path("/home/russ/Desktop/art_training/cubist")
# ---------------------------------------------------------------------------

# (extension, list of magic-byte prefixes) — checked in order
MAGIC_SIGNATURES = [
    (".jpg", [b"\xff\xd8\xff"]),
    (".png", [b"\x89PNG\r\n\x1a\n"]),
    (".gif", [b"GIF87a", b"GIF89a"]),
    (".webp", [b"RIFF"]),  # verified below: bytes 8-12 must be b"WEBP"
    (".bmp", [b"BM"]),
    (".tif", [b"II*\x00", b"MM\x00*"]),
    (".pdf", [b"%PDF"]),
]


def has_extension(name: str) -> bool:
    """True if the filename already carries an extension (dot not at position 0)."""
    if "." not in name:
        return False
    return not name.startswith(".")  # dotfiles like .DS_Store are skipped anyway


def detect_extension(path: Path) -> str | None:
    """Detect a file's extension from its magic bytes / content."""
    with path.open("rb") as f:
        head = f.read(32)

    for ext, prefixes in MAGIC_SIGNATURES:
        for prefix in prefixes:
            if head.startswith(prefix):
                if ext == ".webp" and head[8:12] != b"WEBP":
                    continue  # RIFF container that isn't WebP
                return ext

    # Text-based formats: sniff the first chunk as UTF-8
    try:
        text = head.decode("utf-8", errors="strict").lstrip()
    except UnicodeDecodeError:
        return None
    if text.startswith("<svg") or text.startswith("<?xml"):
        return ".svg"
    return None


def unique_path(dest_dir: Path, filename: str) -> Path:
    """Return a non-colliding path in dest_dir, appending _2, _3, ... if needed."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem, _, suffix = filename.rpartition(".")
    if not stem:
        stem, suffix = filename, ""
    n = 2
    while True:
        candidate = dest_dir / f"{stem}_{n}.{suffix}" if suffix else dest_dir / f"{stem}_{n}"
        if not candidate.exists():
            return candidate
        n += 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Add missing extensions to files in the cubist folder.")
    parser.add_argument("--dry-run", action="store_true", help="preview only, change nothing")
    args = parser.parse_args()

    if not TARGET_DIR.is_dir():
        print(f"error: directory not found: {TARGET_DIR}", file=sys.stderr)
        return 1

    fixed, unknown = 0, 0
    for path in sorted(TARGET_DIR.iterdir()):
        if not path.is_file() or has_extension(path.name):
            continue

        ext = detect_extension(path)
        if ext is None:
            unknown += 1
            print(f"UNKNOWN   {path.name!r} — could not detect type, skipped")
            continue

        new_path = unique_path(TARGET_DIR, path.name + ext)
        if args.dry_run:
            print(f"WOULD FIX {path.name!r} -> {new_path.name!r}")
        else:
            path.rename(new_path)
            print(f"FIXED     {path.name!r} -> {new_path.name!r}")
        fixed += 1

    verb = "would fix" if args.dry_run else "fixed"
    print(f"\n{verb} {fixed} file(s), {unknown} unknown.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
