#!/usr/bin/env python3
"""Build a chunked JSONL corpus from a directory of ebook files.

Books live in ``<library>/<author>/<title-slug>_<source-id>.<ext>``. The author
comes from the folder name and the title from the filename, so the file naming
is the only metadata the pipeline depends on.

Supported formats: .epub, .fb2, .fb2.zip

Output records match the schema of the existing corpus.jsonl (one chunk per
line, with prev/next chunk ids linking a book's chunks in reading order).

Usage:
    python scifi_corpus_creator.py --library /media/russ/ubik/corpi/scifi_books
    python scifi_corpus_creator.py --library <dir> --out <dir>/scifi_corpus.jsonl
    python scifi_corpus_creator.py --library <dir> --report <dir>/ingest_report.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_CREATOR_DIR = REPO_ROOT / "pipeline" / "RAG" / "corpusCreator"
sys.path.insert(0, str(CORPUS_CREATOR_DIR))

from dataModels import Chunk, RecursiveChunker, TokenCounter  # noqa: E402
from textCleanup import (  # noqa: E402
    clean_prose,
    guess_heading,
    is_good_text,
    repair_text,
    score_text_quality,
)

OPF_NS = "{http://www.idpf.org/2007/opf}"
XHTML_NS = "{http://www.w3.org/1999/xhtml}"
FB2_NS = "{http://www.gribuser.ru/xml/fictionbook/2.0}"

SUPPORTED_SUFFIXES = {".epub", ".fb2", ".fb2.zip"}
SOURCE_ID_RE = re.compile(r"_RuLit_[A-Za-z]+_\d+", re.IGNORECASE)
# Russian "end of preview fragment / buy the full version" notices left in some files
BOILERPLATE_RE = re.compile(
    r"Конец ознакомительного фрагмента|купив полную версию|полную версию|"
    r"Безопасно оплатить|ознакомительн",
    re.IGNORECASE,
)
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]{3,}")


@dataclass
class Book:
    path: Path
    author: str
    title: str
    file_type: str


@dataclass
class Unit:
    """A block of text with its position in the book."""

    text: str
    position: int


def title_from_stem(stem: str) -> str:
    """Turn a filename slug into a readable title.

    ``between-planets_RuLit_Net_66347`` -> ``Between Planets``
    """
    stem = SOURCE_ID_RE.sub("", stem)
    stem = re.sub(r"\.fb2$", "", stem, flags=re.IGNORECASE)
    words = stem.replace("-", " ").replace("_", " ").split()
    return " ".join(w.capitalize() if w.islower() else w for w in words)


def discover_books(library: Path) -> list[Book]:
    books: list[Book] = []
    for path in sorted(library.rglob("*")):
        if not path.is_file():
            continue
        name = path.name.lower()
        if not (name.endswith(".epub") or name.endswith(".fb2") or name.endswith(".fb2.zip")):
            continue
        author = path.parent.name if path.parent != library else "Unknown"
        books.append(
            Book(
                path=path,
                author=author.strip(),
                title=title_from_stem(path.stem),
                file_type=".fb2" if name.endswith((".fb2", ".fb2.zip")) else ".epub",
            )
        )
    return books


# ---------------------------------------------------------------------------
# Readers: each yields (position, text) units in reading order
# ---------------------------------------------------------------------------

def read_epub(path: Path) -> list[Unit]:
    """Yield one unit per spine document, in spine order."""
    units: list[Unit] = []
    with zipfile.ZipFile(path) as archive:
        container = ET.fromstring(archive.read("META-INF/container.xml"))
        opf_path = next(e.get("full-path") for e in container.iter() if e.get("full-path"))
        opf = ET.fromstring(archive.read(opf_path))
        base = PurePosixPath(opf_path).parent

        items = {it.get("id"): it for it in opf.iter(OPF_NS + "item")}
        for itemref in opf.iter(OPF_NS + "itemref"):
            item = items.get(itemref.get("idref"))
            if item is None or item.get("media-type") != "application/xhtml+xml":
                continue
            href = item.get("href") or ""
            member = str(base / href)
            try:
                doc = ET.fromstring(archive.read(member))
            except (KeyError, ET.ParseError) as exc:
                print(f"  warn: skipping unreadable spine doc {href!r} in {path.name}: {exc}")
                continue
            paragraphs = [
                normalize_spaces("".join(p.itertext()))
                for p in doc.iter(XHTML_NS + "p")
            ]
            text = "\n\n".join(p for p in paragraphs if p)
            if text:
                units.append(Unit(text=text, position=len(units) + 1))
    return units


def read_fb2(path: Path) -> list[Unit]:
    """Yield one unit per top-level <section> of the main body."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            fb2_name = next(n for n in archive.namelist() if n.lower().endswith(".fb2"))
            root = ET.fromstring(archive.read(fb2_name))
    else:
        root = ET.fromstring(path.read_bytes())

    body = root.find(FB2_NS + "body")
    if body is None:
        return []
    units: list[Unit] = []
    for section in body.findall(FB2_NS + "section"):
        paragraphs = [
            normalize_spaces("".join(p.itertext()))
            for p in section.iter(FB2_NS + "p")
        ]
        text = "\n\n".join(p for p in paragraphs if p)
        if text:
            units.append(Unit(text=text, position=len(units) + 1))
    return units


def read_book(book: Book) -> list[Unit]:
    if book.file_type == ".epub":
        return read_epub(book.path)
    return read_fb2(book.path)


def normalize_spaces(text: str) -> str:
    return " ".join(text.split()).strip()


# ---------------------------------------------------------------------------
# Corpus assembly
# ---------------------------------------------------------------------------

def is_boilerplate(text: str) -> bool:
    return bool(BOILERPLATE_RE.search(text)) or len(CYRILLIC_RE.findall(text)) >= 3


def strip_trailing_boilerplate(units: list[Unit]) -> tuple[list[Unit], bool]:
    """Drop trailing site notices so they never reach the corpus.

    Notices are removed paragraph by paragraph from the end, so a notice is
    caught whether it sits in its own document or shares one with real text.
    Returns (units, is_partial); a preview notice means the file holds only
    part of the book.
    """
    is_partial = False
    while units:
        paragraphs = units[-1].text.split("\n\n")
        while paragraphs and is_boilerplate(paragraphs[-1]):
            is_partial = True
            paragraphs.pop()
        if paragraphs:
            units[-1].text = "\n\n".join(paragraphs)
            break
        units = units[:-1]
    return units, is_partial


def merge_small_pieces(
    pieces: list[str],
    positions: list[int],
    chunker: RecursiveChunker,
) -> tuple[list[str], list[int]]:
    """Merge undersized pieces, carrying each piece's position along.

    Mirrors RecursiveChunker.merge_small_chunks; a merged piece takes the
    position of the last piece folded into it.
    """
    merged: list[str] = []
    merged_pos: list[int] = []
    buffer = ""
    buffer_pos = 0

    for piece, pos in zip(pieces, positions):
        piece = piece.strip()
        if not piece:
            continue
        if not buffer:
            buffer, buffer_pos = piece, pos
            continue
        if chunker.token_counter.count(buffer) < chunker.min_chunk_tokens:
            candidate = buffer + "\n\n" + piece
            if chunker.token_counter.count(candidate) <= chunker.max_tokens:
                buffer, buffer_pos = candidate, pos
                continue
            merged.append(buffer)
            merged_pos.append(buffer_pos)
            buffer, buffer_pos = piece, pos
        else:
            merged.append(buffer)
            merged_pos.append(buffer_pos)
            buffer, buffer_pos = piece, pos

    if buffer:
        merged.append(buffer)
        merged_pos.append(buffer_pos)

    if len(merged) >= 2 and chunker.token_counter.count(merged[-1]) < chunker.min_chunk_tokens:
        candidate = merged[-2] + "\n\n" + merged[-1]
        if chunker.token_counter.count(candidate) <= chunker.max_tokens:
            merged[-2] = candidate
            merged_pos[-2] = merged_pos[-1]
            merged.pop()
            merged_pos.pop()

    return merged, merged_pos


def build_chunks(
    units: list[Unit],
    book: Book,
    chunker: RecursiveChunker,
    seen_hashes: set[str],
) -> tuple[list[Chunk], str]:
    """Chunk one book. Returns (chunks, status)."""
    if not units:
        return [], "empty"

    units, is_partial = strip_trailing_boilerplate(units)
    if not units:
        return [], "boilerplate_only"

    full_text = "\n\n".join(u.text for u in units)
    content_hash = hashlib.sha1(
        unicodedata.normalize("NFKC", full_text).encode("utf-8")
    ).hexdigest()

    if content_hash in seen_hashes:
        return [], "duplicate"
    seen_hashes.add(content_hash)

    pieces: list[str] = []
    positions: list[int] = []
    for unit in units:
        unit_pieces = chunker.chunk_text(unit.text)
        pieces.extend(unit_pieces)
        positions.extend([unit.position] * len(unit_pieces))
    pieces, positions = merge_small_pieces(pieces, positions, chunker)

    doc_id = hashlib.sha1(
        f"{book.path.resolve()}|{book.author}|{book.title}".encode()
    ).hexdigest()[:16]

    chunks: list[Chunk] = []
    for piece, position in zip(pieces, positions):
        text = repair_text(clean_prose(piece))
        if not is_good_text(text, min_score=0.60, min_words=30):
            continue
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}:{len(chunks):06d}",
                author=book.author,
                title=book.title,
                source=str(book.path),
                file_type=book.file_type,
                page_start=position,
                page_end=position,
                section_type="prose",
                section_heading=guess_heading(text),
                text=text,
                token_count=chunker.token_counter.count(text),
                quality_score=score_text_quality(text),
            )
        )

    for i, chunk in enumerate(chunks):
        chunk.prev_chunk_id = chunks[i - 1].chunk_id if i > 0 else None
        chunk.next_chunk_id = chunks[i + 1].chunk_id if i + 1 < len(chunks) else None

    if not chunks:
        return chunks, "no_chunks"
    return chunks, "partial" if is_partial else "ok"


def write_jsonl(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def write_report(rows: list[dict], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "author", "title", "chunks", "status"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a chunked JSONL corpus from a directory of ebooks."
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=Path("/media/russ/ubik/corpi/scifi_books"),
        help="Directory holding <author>/<title>.<ext> ebook files",
    )
    parser.add_argument("--out", type=Path, help="Output JSONL path (default: <library>/scifi_corpus.jsonl)")
    parser.add_argument("--report", type=Path, help="Per-book CSV report path (default: <library>/ingest_report.csv)")
    parser.add_argument("--target-tokens", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--overlap-tokens", type=int, default=40)
    parser.add_argument("--min-chunk-tokens", type=int, default=40)
    args = parser.parse_args()

    library = args.library.expanduser()
    if not library.is_dir():
        parser.error(f"Not a directory: {library}")

    out_path = args.out or library / "scifi_corpus.jsonl"
    report_path = args.report or library / "ingest_report.csv"

    token_counter = TokenCounter()
    chunker = RecursiveChunker(
        token_counter=token_counter,
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        min_chunk_tokens=args.min_chunk_tokens,
    )

    books = discover_books(library)
    if not books:
        parser.error(f"No ebook files found under {library}")

    all_chunks: list[Chunk] = []
    report_rows: list[dict] = []
    seen_hashes: set[str] = set()

    for book in books:
        try:
            units = read_book(book)
            chunks, status = build_chunks(units, book, chunker, seen_hashes)
        except Exception as exc:  # keep going: one bad file must not sink the run
            chunks, status = [], f"error: {type(exc).__name__}: {exc}"
        all_chunks.extend(chunks)
        report_rows.append(
            {
                "path": str(book.path),
                "author": book.author,
                "title": book.title,
                "chunks": len(chunks),
                "status": status,
            }
        )
        print(f"{status:>10}  chunks={len(chunks):5}  {book.author} / {book.title}")

    write_jsonl(all_chunks, out_path)
    write_report(report_rows, report_path)

    print(
        json.dumps(
            {
                "books": len(books),
                "chunks": len(all_chunks),
                "output": str(out_path),
                "report": str(report_path),
                "tokenizer": token_counter.encoding_name,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
