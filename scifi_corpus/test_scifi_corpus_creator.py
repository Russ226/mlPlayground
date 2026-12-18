"""Tests for scifi_corpus_creator."""
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scifi_corpus_creator as s  # noqa: E402

from dataModels import RecursiveChunker, TokenCounter  # noqa: E402


@pytest.fixture
def chunker() -> RecursiveChunker:
    return RecursiveChunker(
        token_counter=TokenCounter(),
        target_tokens=300,
        max_tokens=400,
        overlap_tokens=40,
        min_chunk_tokens=40,
    )


def make_book(tmp_path: Path, name: str, author: str = "An Author") -> s.Book:
    folder = tmp_path / author
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("x", encoding="utf-8")
    return s.Book(path=path, author=author, title=s.title_from_stem(path.stem), file_type=".epub")


def write_epub(path: Path, docs: list[list[str]]) -> None:
    """Write a minimal EPUB; each doc is a list of paragraphs."""
    container = (
        '<?xml version="1.0"?><container version="1.0" '
        'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OPS/content.opf"/></rootfiles></container>'
    )
    items = "".join(
        f'<item id="d{i}" href="d{i}.xhtml" media-type="application/xhtml+xml"/>'
        for i in range(len(docs))
    )
    itemrefs = "".join(f'<itemref idref="d{i}"/>' for i in range(len(docs)))
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
        f"<manifest>{items}</manifest><spine>{itemrefs}</spine></package>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml", container)
        z.writestr("OPS/content.opf", opf)
        for i, body in enumerate(docs):
            z.writestr(
                f"OPS/d{i}.xhtml",
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                + "".join(f"<p>{p}</p>" for p in body)
                + "</body></html>",
            )


LONG = " ".join(f"word{i}" for i in range(60)) + "."


def test_title_from_stem_strips_source_id_and_slugifies():
    assert s.title_from_stem("between-planets_RuLit_Net_66347") == "Between Planets"
    assert s.title_from_stem("the-last-question_RuLit_Me_385223") == "The Last Question"
    # Path.stem of "x.fb2.zip" is "x.fb2", so the .fb2 must be stripped too
    assert s.title_from_stem("we-can-build-you_RuLit_Net_67617.fb2") == "We Can Build You"


def test_discover_books_ignores_non_book_files(tmp_path: Path):
    make_book(tmp_path, "a-book_RuLit_Net_1.epub")
    (tmp_path / "An Author" / "notes.txt").write_text("not a book", encoding="utf-8")
    (tmp_path / "scifi_corpus.jsonl").write_text("", encoding="utf-8")
    books = s.discover_books(tmp_path)
    assert [b.path.name for b in books] == ["a-book_RuLit_Net_1.epub"]
    assert books[0].author == "An Author"
    assert books[0].file_type == ".epub"


def test_read_epub_returns_one_unit_per_spine_doc_in_order(tmp_path: Path):
    path = tmp_path / "book.epub"
    write_epub(path, [["first doc"], ["second", "doc"], []])
    units = s.read_epub(path)
    assert [u.text for u in units] == ["first doc", "second\n\ndoc"]
    assert [u.position for u in units] == [1, 2]


def test_identical_books_are_deduplicated(tmp_path: Path, chunker: RecursiveChunker):
    docs = [[LONG] * 6]
    a = make_book(tmp_path, "same_RuLit_Net_1.epub")
    b = make_book(tmp_path, "same_RuLit_Net_2.epub")
    write_epub(a.path, docs)
    write_epub(b.path, docs)

    seen: set[str] = set()
    first, status_a = s.build_chunks(s.read_book(a), a, chunker, seen)
    second, status_b = s.build_chunks(s.read_book(b), b, chunker, seen)

    assert status_a == "ok" and len(first) > 0
    assert status_b == "duplicate" and second == []


def test_trailing_preview_boilerplate_is_dropped_and_flagged(tmp_path: Path, chunker: RecursiveChunker):
    book = make_book(tmp_path, "partial_RuLit_Net_1.epub")
    notice = "Конец ознакомительного фрагмента Прочитайте эту книгу целиком купив полную версию."
    write_epub(book.path, [[LONG] * 6, [notice]])

    chunks, status = s.build_chunks(s.read_book(book), book, chunker, set())

    assert status == "partial"
    assert len(chunks) > 0
    assert all("ознакомительного" not in c.text for c in chunks)


def test_notice_sharing_a_document_with_story_text_is_still_stripped(tmp_path: Path, chunker: RecursiveChunker):
    book = make_book(tmp_path, "shared_RuLit_Net_1.epub")
    notice = "Конец ознакомительного фрагмента Прочитайте эту книгу целиком купив полную версию."
    # notice shares a document with real story text
    write_epub(book.path, [[LONG] * 6, [notice]])
    chunks, status = s.build_chunks(s.read_book(book), book, chunker, set())

    assert status == "partial"
    assert len(chunks) > 0
    assert all("ознакомительного" not in c.text for c in chunks)


def test_chunks_link_in_reading_order_and_respect_max_tokens(tmp_path: Path, chunker: RecursiveChunker):
    book = make_book(tmp_path, "linked_RuLit_Net_1.epub")
    write_epub(book.path, [[LONG] * 40])
    chunks, status = s.build_chunks(s.read_book(book), book, chunker, set())

    assert status == "ok"
    assert len(chunks) >= 3
    assert all(c.token_count <= chunker.max_tokens for c in chunks)
    assert chunks[0].prev_chunk_id is None and chunks[-1].next_chunk_id is None
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.prev_chunk_id == prev.chunk_id
        assert prev.next_chunk_id == cur.chunk_id


def test_output_matches_existing_corpus_schema(tmp_path: Path, chunker: RecursiveChunker):
    book = make_book(tmp_path, "schema_RuLit_Net_1.epub")
    write_epub(book.path, [[LONG] * 6])
    chunks, _ = s.build_chunks(s.read_book(book), book, chunker, set())
    out = tmp_path / "out.jsonl"
    s.write_jsonl(chunks, out)

    record = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    reference = json.loads(
        Path(__file__).resolve().parent.parent.joinpath("corpus.jsonl")
        .open(encoding="utf-8")
        .readline()
    )
    assert list(record.keys()) == list(reference.keys())
