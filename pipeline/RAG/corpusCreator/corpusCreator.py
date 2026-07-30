from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from dataModels import Section, Chunk, RawBlock, TokenCounter, RecursiveChunker
from textCleanup import clean_native_text, clean_prose, repair_text, split_bibliography_entries, expand_idem, looks_like_bibliography, make_doc_id, guess_heading, spaced_letter_ratio, page_quality,  score_text_quality, is_good_text, looks_like_noise, looks_like_page_junk, reject_debug, is_header_or_footer
from corpusConstants import WORD_RE, REPEATED_CHAR_RE
import pymupdf

def page_image_coverage(page) -> float:
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    max_cov = 0.0

    for img in page.get_images(full=True):
        xref = img[0]
        try:
            rects = page.get_image_rects(xref, transform=False)
        except Exception:
            continue
        for rect in rects:
            inter = rect & page.rect
            if inter.is_empty:
                continue
            cov = abs(inter) / page_area
            if cov > max_cov:
                max_cov = cov

    return max_cov


def page_has_glyphless_font(page) -> bool:
    try:
        fonts = page.get_fonts()
    except Exception:
        return False

    for font in fonts:
        if any(isinstance(x, str) and "GlyphLessFont" in x for x in font):
            return True
    return False


def is_scanned_page(page, min_text_chars: int = 40, min_image_coverage: float = 0.90) -> bool:
    text = clean_native_text(page.get_text("text") or "")
    text_chars = len(text)
    image_cov = page_image_coverage(page)
    has_glyphless = page_has_glyphless_font(page)

    if text_chars < min_text_chars and image_cov >= min_image_coverage:
        return True

    if has_glyphless and image_cov >= 0.50:
        return True

    return False


def reject_scanned_pdf(doc, sample_pages: int = 8, reject_ratio: float = 0.70) -> tuple[bool, dict]:
    total = len(doc)
    if total == 0:
        return True, {"reason": "empty_pdf", "scanned_pages": 0, "sampled_pages": 0}

    if total <= sample_pages:
        indices = list(range(total))
    else:
        step = max(total // sample_pages, 1)
        indices = list(range(0, total, step))[:sample_pages]

    scanned = sum(1 for i in indices if is_scanned_page(doc[i]))
    ratio = scanned / max(len(indices), 1)
    reject = ratio >= reject_ratio

    return reject, {
        "reason": "scanned_pdf" if reject else "not_scanned_pdf",
        "scanned_pages": scanned,
        "sampled_pages": len(indices),
        "ratio": round(ratio, 3),
    }


def should_keep_page(text: str) -> bool:
    words = WORD_RE.findall(text)

    if len(words) < 20:
        return False
    if REPEATED_CHAR_RE.search(text):
        return False
    if spaced_letter_ratio(text) > 0.20:
        return False
    return page_quality(text) > 0.50


def merge_tiny_blocks(
    blocks: list[RawBlock],
    token_counter: TokenCounter,
    min_tokens: int = 40,
    max_merge_tokens: int = 220,
) -> list[RawBlock]:
    merged: list[RawBlock] = []
    buffer: RawBlock | None = None

    for block in blocks:
        text = repair_text(block.text)
        if not text:
            continue

        current = RawBlock(page=block.page, text=text, bbox=block.bbox)
        tokens = token_counter.count(text)

        if buffer is None:
            buffer = current
            continue

        candidate = buffer.text + "\n\n" + current.text
        if (
            buffer.page == current.page
            and (token_counter.count(buffer.text) < min_tokens or tokens < min_tokens)
            and token_counter.count(candidate) <= max_merge_tokens
        ):
            buffer = RawBlock(page=buffer.page, text=candidate, bbox=buffer.bbox)
        else:
            merged.append(buffer)
            buffer = current

    if buffer is not None:
        merged.append(buffer)

    return merged


def collect_page_blocks(page, page_num: int) -> list[RawBlock]:
    page_height = float(page.rect.height)

    page_text = repair_text(page.get_text("text", sort=True))

    if not should_keep_page(page_text):
        return []

    if not is_good_text(page_text, min_score=0.50, min_words=20):
        reject_debug("reject_page", page_text)
        return []

    page_dict = page.get_text("dict", sort=True)
    raw_blocks: list[RawBlock] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue

        lines = []
        for line in block.get("lines", []):
            spans = [s.get("text", "") for s in line.get("spans", [])]
            line_text = "".join(spans).strip()
            if line_text:
                lines.append(line_text)

        block_text = "\n".join(lines).strip()
        if not block_text:
            continue

        rb = RawBlock(
            page=page_num,
            text=block_text,
            bbox=tuple(block.get("bbox", [])) if block.get("bbox") else None,
        )

        if is_header_or_footer(rb, page_height):
            continue

        cleaned = repair_text(block_text)
        if not cleaned:
            continue

        if looks_like_page_junk(cleaned) or looks_like_noise(cleaned):
            continue

        if not is_good_text(cleaned, min_score=0.55, min_words=12):
            reject_debug("reject_block", cleaned)
            continue

        raw_blocks.append(RawBlock(page=page_num, text=cleaned, bbox=rb.bbox))

    return raw_blocks


# ---------------------------------------------------------------------------
# Document readers
# ---------------------------------------------------------------------------

def extract_pdf_epub_sections( path: str, author: str, title: str, token_counter: TokenCounter) -> list[Section]:
    sections: list[Section] = []
    doc_id = make_doc_id(path, author, title)
    doc = pymupdf.open(path)

    try:
        if Path(path).suffix.lower() == ".pdf":
            reject, info = reject_scanned_pdf(doc)
            if reject:
                print("ocr_pdf_scanned", path, json.dumps(info))
                from ocr_reader import ocr_pdf_to_markdown, ocr_text_to_sections
                ocr_doc = ocr_pdf_to_markdown(path)
                return ocr_text_to_sections(path, author, title, ocr_doc)

        raw_blocks: list[RawBlock] = []
        for i, page in enumerate(doc):
            raw_blocks.extend(collect_page_blocks(page, i + 1))

        merged_blocks = merge_tiny_blocks(
            raw_blocks,
            token_counter=token_counter,
            min_tokens=40,
            max_merge_tokens=220,
        )

        for block in merged_blocks:
            block_text = repair_text(block.text)
            if not block_text:
                continue

            q = score_text_quality(block_text)

            if looks_like_bibliography(block_text):
                entries = expand_idem(split_bibliography_entries(block_text))
                sections.append(
                    Section(
                        doc_id=doc_id,
                        author=author,
                        title=title,
                        source=path,
                        file_type=Path(path).suffix.lower(),
                        page=block.page,
                        section_type="bibliography",
                        entries=entries,
                        text="\n".join(e["expanded"] for e in entries),
                        heading=None,
                        quality_score=q,
                    )
                )
            else:
                sections.append(
                    Section(
                        doc_id=doc_id,
                        author=author,
                        title=title,
                        source=path,
                        file_type=Path(path).suffix.lower(),
                        page=block.page,
                        section_type="prose",
                        text=block_text,
                        heading=guess_heading(block_text),
                        entries=None,
                        quality_score=q,
                    )
                )
    finally:
        doc.close()

    return sections


def read_djvu_sections(path: str, author: str, title: str) -> list[Section]:
    result = subprocess.run(
        ["djvutxt", path],
        capture_output=True,
        text=True,
        check=True
    )
    text = clean_prose(result.stdout)
    if not text or looks_like_noise(text):
        return []

    doc_id = make_doc_id(path, author, title)
    q = score_text_quality(text)

    if looks_like_bibliography(text):
        entries = expand_idem(split_bibliography_entries(text))
        return [Section(
            doc_id=doc_id,
            author=author,
            title=title,
            source=path,
            file_type=".djvu",
            page=None,
            section_type="bibliography",
            entries=entries,
            text="\n".join(e["expanded"] for e in entries),
            heading=None,
            quality_score=q,
        )]

    return [Section(
        doc_id=doc_id,
        author=author,
        title=title,
        source=path,
        file_type=".djvu",
        page=None,
        section_type="prose",
        text=text,
        heading=None,
        entries=None,
        quality_score=q,
    )]


def read_document(
    path: str,
    author: str,
    title: str,
    token_counter: TokenCounter,
) -> list[Section]:
    ext = Path(path).suffix.lower()
    if ext in {".pdf", ".epub"}:
        return extract_pdf_epub_sections(path, author, title, token_counter)
    elif ext == ".djvu":
        return read_djvu_sections(path, author, title)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ---------------------------------------------------------------------------
# Chunk assembly
# ---------------------------------------------------------------------------

def sections_to_chunks(sections: list[Section], chunker: RecursiveChunker) -> list[Chunk]:
    chunks: list[Chunk] = []
    per_doc_counter: dict[str, int] = {}

    for section in sections:
        if section.section_type == "bibliography" and section.entries:
            for entry in section.entries:
                text = clean_prose(entry["expanded"])
                text = repair_text(text)
                q = score_text_quality(text)

                if not is_good_text(text, min_score=0.35, min_words=6):
                    reject_debug("reject_bib_chunk", text)
                    continue

                tokens = chunker.token_counter.count(text)
                if tokens < 4:
                    continue

                idx = per_doc_counter.get(section.doc_id, 0)
                per_doc_counter[section.doc_id] = idx + 1

                chunks.append(
                    Chunk(
                        doc_id=section.doc_id,
                        chunk_id=f"{section.doc_id}:{idx:06d}",
                        author=section.author,
                        title=section.title,
                        source=section.source,
                        file_type=section.file_type,
                        page_start=section.page,
                        page_end=section.page,
                        section_type="bibliography",
                        section_heading=section.heading,
                        text=text,
                        token_count=tokens,
                        quality_score=q,
                        bibliography_entry=entry,
                    )
                )
            continue

        pieces = chunker.merge_small_chunks(chunker.chunk_text(section.text))
        for piece in pieces:
            text = repair_text(piece)
            text = clean_prose(text)
            q = score_text_quality(text)

            if not is_good_text(text, min_score=0.60, min_words=30):
                reject_debug("reject_chunk", text)
                continue

            tokens = chunker.token_counter.count(text)
            if tokens < chunker.min_chunk_tokens:
                continue

            idx = per_doc_counter.get(section.doc_id, 0)
            per_doc_counter[section.doc_id] = idx + 1

            chunks.append(
                Chunk(
                    doc_id=section.doc_id,
                    chunk_id=f"{section.doc_id}:{idx:06d}",
                    author=section.author,
                    title=section.title,
                    source=section.source,
                    file_type=section.file_type,
                    page_start=section.page,
                    page_end=section.page,
                    section_type=section.section_type,
                    section_heading=section.heading,
                    text=text,
                    token_count=tokens,
                    quality_score=q,
                )
            )

    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[chunk.doc_id].append(chunk)

    for doc_chunks in by_doc.values():
        for i, chunk in enumerate(doc_chunks):
            chunk.prev_chunk_id = doc_chunks[i - 1].chunk_id if i > 0 else None
            chunk.next_chunk_id = doc_chunks[i + 1].chunk_id if i + 1 < len(doc_chunks) else None

    return chunks


def load_booklist(csv_path, limit=None):
    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        for idx, row in enumerate(reader):
            if limit is not None and idx >= limit:
                break
            if len(row) < 3:
                print(f"skip_bad_row: line {idx} -> {row}")
                continue
            yield row[0], row[2], row[1]


def write_jsonl(chunks: list[Chunk], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def main():
    csv_path = "/media/russ/Shit/bookList.csv"
    out_path = "corpus.jsonl"

    target_tokens = 300
    max_tokens = 400
    overlap_tokens = 40
    min_chunk_tokens = 40

    token_counter = TokenCounter()
    chunker = RecursiveChunker(
        token_counter=token_counter,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        min_chunk_tokens=min_chunk_tokens,
    )
    book_stats = []
    sections: list[Section] = []
    for path, author, title in load_booklist(csv_path):
        try:
            secs = read_document(path, author, title, token_counter)
            book_stats.append({
                "path": path, "title": title,
                "sections": len(secs),
                "status": "ok" if secs else "zero_sections",
            })
            sections.extend(secs)
        except Exception as e:
            book_stats.append({
                "path": path, "title": title,
                "sections": 0, "status": f"error: {e}",
            })
            print("skip:", path, e)

    with open("ingest_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "title", "sections", "status"])
        writer.writeheader()
        writer.writerows(book_stats)        

        chunks = sections_to_chunks(sections, chunker)
        write_jsonl(chunks, out_path)

    print(json.dumps({
        "sections": len(sections),
        "chunks": len(chunks),
        "output": out_path,
        "tokenizer": token_counter.encoding_name,
        "target_tokens": target_tokens,
        "max_tokens": max_tokens,
        "min_chunk_tokens": min_chunk_tokens,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()