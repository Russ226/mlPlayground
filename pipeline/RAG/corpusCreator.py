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
from typing import Iterable

import pymupdf
import tiktoken


IDEM_RE = re.compile(r"^\s*(idem|id\.)\s*,?\s*", re.I)
YEAR_PAREN_RE = re.compile(r"\((?:[^()]*,\s*)?\d{4}\)")
HEADING_RE = re.compile(
    r"^(?:chapter|part|section|appendix|contents|bibliography|references|index|[ivxlcdm]+\.|\d+(?:\.\d+)*)\b",
    re.I,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[])")
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
REPEATED_CHAR_RE = re.compile(r"(.)\1{5,}")
SPACED_LETTERS_RE = re.compile(r"(?:\b\w\b[ \t]+){4,}\b\w\b")
PAGE_LABEL_RE = re.compile(r"^(page\s+\d+|\d+|[ivxlcdm]+)$", re.I)
TOC_DOTS_RE = re.compile(r"\.{4,}|\b\d+\s*$")


@dataclass
class Section:
    doc_id: str
    author: str
    title: str
    source: str
    file_type: str
    page: int | None
    section_type: str
    text: str
    heading: str | None = None
    entries: list[dict] | None = None
    extraction_mode: str = "native"
    quality_score: float = 1.0


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    author: str
    title: str
    source: str
    file_type: str
    page_start: int | None
    page_end: int | None
    section_type: str
    section_heading: str | None
    text: str
    token_count: int
    quality_score: float
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    bibliography_entry: dict | None = None
    extraction_mode: str = "native"


@dataclass
class RawBlock:
    page: int
    text: str
    bbox: tuple[float, float, float, float] | None = None
    extraction_mode: str = "native"


class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encoding.encode(text))


# ---------------------------------------------------------------------------
# Text normalization / cleaning / repair
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    text = text.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    return text.strip()


def clean_native_text(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def clean_prose(text: str) -> str:
    return clean_native_text(text)


def collapse_spaced_letters(text: str) -> str:
    parts = text.split()
    out = []
    i = 0

    while i < len(parts):
        if len(parts[i]) == 1 and parts[i].isalpha():
            j = i
            buf = []
            while j < len(parts) and len(parts[j]) == 1 and parts[j].isalpha():
                buf.append(parts[j])
                j += 1
            if len(buf) >= 3:
                out.append("".join(buf))
                i = j
                continue
        out.append(parts[i])
        i += 1

    return " ".join(out)


def aggressive_spacing_repair(text: str) -> str:
    prev = None
    cur = text
    for _ in range(3):
        if cur == prev:
            break
        prev = cur
        cur = collapse_spaced_letters(cur)
        cur = re.sub(r"\b([A-Za-z])\s+([A-Za-z])\s+([A-Za-z])\b", lambda m: "".join(m.groups()), cur)
        cur = re.sub(r"\s+", " ", cur).strip()
    return cur


def repair_text(text: str) -> str:
    """Native-only text repair. OCR repair path removed."""
    t = clean_native_text(text)
    if spaced_letter_ratio(t) > 0.20 or SPACED_LETTERS_RE.search(t):
        return aggressive_spacing_repair(t)
    return t


def split_bibliography_entries(text: str) -> list[str]:
    text = normalize_text(text).replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()

    out, buf, depth = [], [], 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)

        if ch == ";" and depth == 0:
            item = "".join(buf).strip(" ,;")
            if item:
                out.append(item)
            buf = []
        else:
            buf.append(ch)

    tail = "".join(buf).strip(" ,;")
    if tail:
        out.append(tail)
    return out


def expand_idem(entries: list[str]) -> list[dict]:
    prev_author = None
    out = []

    for entry in entries:
        raw = entry
        if IDEM_RE.match(entry) and prev_author:
            entry = IDEM_RE.sub(prev_author + ", ", entry, count=1)

        m = re.match(r"^\s*([^,]+),", entry)
        author = m.group(1).strip() if m else prev_author
        if author:
            prev_author = author

        out.append({
            "raw": raw,
            "expanded": entry,
            "author": author,
        })

    return out


def looks_like_bibliography(text: str) -> bool:
    t = normalize_text(text)
    return t.count(";") >= 2 and len(YEAR_PAREN_RE.findall(t)) >= 2


def make_doc_id(path: str, author: str, title: str) -> str:
    s = f"{Path(path).resolve()}|{author}|{title}"
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def guess_heading(block_text: str) -> str | None:
    lines = [ln.strip() for ln in normalize_text(block_text).split("\n") if ln.strip()]
    if not lines:
        return None
    first = lines[0]
    if len(lines) <= 3 and len(first) <= 120:
        if first.isupper() or HEADING_RE.match(first):
            return first
    return None


def word_stats(text: str) -> tuple[int, int]:
    words = [w.lower() for w in WORD_RE.findall(text)]
    return len(words), len(set(words))


def alphabetic_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isalpha() for c in chars) / len(chars)


def spaced_letter_ratio(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    single_char_words = sum(1 for w in words if len(w) == 1 and w.isalpha())
    return single_char_words / len(words)


def repeated_bigram_ratio(text: str) -> float:
    words = [w.lower() for w in WORD_RE.findall(text)]
    if len(words) < 2:
        return 0.0
    bigrams = [tuple(words[i:i + 2]) for i in range(len(words) - 1)]
    counts = Counter(bigrams)
    return max(counts.values()) / len(bigrams)


def page_quality(text: str) -> float:
    words = WORD_RE.findall(text.lower())
    if not words:
        return 0.0
    distinct = len(set(words))
    alpha = sum(c.isalpha() for c in text if not c.isspace())
    total = sum(not c.isspace() for c in text)
    return (distinct / len(words)) * (alpha / max(total, 1))


def text_quality_metrics(text: str) -> dict:
    words = WORD_RE.findall(text.lower())
    nonspace = [c for c in text if not c.isspace()]
    alpha = sum(c.isalpha() for c in nonspace)
    digit = sum(c.isdigit() for c in nonspace)
    single_char_words = sum(1 for w in text.split() if len(w) == 1 and w.isalpha())
    distinct = len(set(words)) if words else 0

    return {
        "word_count": len(words),
        "distinct_ratio": (distinct / len(words)) if words else 0.0,
        "alpha_ratio": (alpha / len(nonspace)) if nonspace else 0.0,
        "digit_ratio": (digit / len(nonspace)) if nonspace else 0.0,
        "spaced_letter_ratio": (single_char_words / max(len(text.split()), 1)),
        "repeated_bigram_ratio": repeated_bigram_ratio(text),
        "has_repeated_chars": bool(REPEATED_CHAR_RE.search(text)),
    }


def score_text_quality(text: str) -> float:
    m = text_quality_metrics(text)
    score = 1.0

    if m["word_count"] < 10:
        score -= 0.10
    if m["distinct_ratio"] < 0.35:
        score -= 0.20
    if m["alpha_ratio"] < 0.60:
        score -= 0.20
    if m["spaced_letter_ratio"] > 0.20:
        score -= 0.30
    if m["repeated_bigram_ratio"] > 0.25:
        score -= 0.20
    if m["has_repeated_chars"]:
        score -= 0.30

    return max(0.0, min(1.0, score))


def is_good_text(text: str, min_score: float = 0.55, min_words: int = 10) -> bool:
    m = text_quality_metrics(text)
    if m["word_count"] < min_words:
        return False
    return score_text_quality(text) >= min_score


def looks_like_noise(text: str) -> bool:
    t = clean_prose(text)
    if not t:
        return True
    wc, distinct = word_stats(t)
    if REPEATED_CHAR_RE.search(t):
        return True
    if wc >= 6 and distinct / max(wc, 1) < 0.18:
        return True
    if wc >= 6 and alphabetic_ratio(t) < 0.45:
        return True
    if wc >= 6 and spaced_letter_ratio(t) > 0.45:
        return True
    if wc >= 6 and repeated_bigram_ratio(t) > 0.35:
        return True
    if wc >= 2 and SPACED_LETTERS_RE.search(t):
        return True
    return False


def looks_like_page_junk(text: str) -> bool:
    t = clean_prose(text)
    if not t:
        return True
    lines = [ln.strip() for ln in normalize_text(text).split("\n") if ln.strip()]
    joined = " ".join(lines)
    if PAGE_LABEL_RE.fullmatch(joined):
        return True
    if len(lines) <= 2 and len(joined) <= 80 and TOC_DOTS_RE.search(joined):
        return True
    if len(lines) == 1 and len(joined) <= 12 and not any(ch.isalpha() for ch in joined):
        return True
    return False


def reject_debug(label: str, text: str) -> None:
    m = text_quality_metrics(text)
    preview = text[:200].replace("\n", " ")
    print(label, json.dumps(m, ensure_ascii=False), preview)


def is_header_or_footer(block: RawBlock, page_height: float | None) -> bool:
    if not block.bbox or not page_height:
        return False
    _, y0, _, y1 = block.bbox
    block_height = y1 - y0
    if block_height <= 0:
        return False
    near_top = y0 < page_height * 0.08
    near_bottom = y1 > page_height * 0.92
    short = block_height < page_height * 0.05
    return short and (near_top or near_bottom)


# ---------------------------------------------------------------------------
# Scanned-PDF detection & rejection (replaces OCR path entirely)
# ---------------------------------------------------------------------------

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
# Chunking
# ---------------------------------------------------------------------------

class RecursiveChunker:
    def __init__(
        self,
        token_counter: TokenCounter,
        target_tokens: int = 300,
        max_tokens: int = 400,
        overlap_tokens: int = 40,
        min_chunk_tokens: int = 40,
    ):
        self.token_counter = token_counter
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_chunk_tokens = min_chunk_tokens

    def chunk_text(self, text: str) -> list[str]:
        text = clean_prose(text)
        if not text:
            return []
        if self.token_counter.count(text) <= self.max_tokens:
            return [text]

        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        if len(paragraphs) > 1:
            return self._pack_units(paragraphs)

        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if len(sentences) > 1:
            return self._pack_units(sentences)

        return self._hard_split(text)

    def _pack_units(self, units: list[str]) -> list[str]:
        out = []
        cur = []
        cur_tokens = 0

        for unit in units:
            t = self.token_counter.count(unit)
            if t > self.max_tokens:
                if cur:
                    out.append("\n\n".join(cur).strip())
                    cur, cur_tokens = [], 0
                out.extend(self.chunk_text(unit))
                continue

            if cur and cur_tokens + t > self.target_tokens:
                out.append("\n\n".join(cur).strip())
                cur = self._overlap_seed(cur)
                cur_tokens = sum(self.token_counter.count(x) for x in cur)

            cur.append(unit)
            cur_tokens += t

        if cur:
            out.append("\n\n".join(cur).strip())

        return [x for x in out if x]

    def _overlap_seed(self, units: list[str]) -> list[str]:
        seed = []
        total = 0
        for unit in reversed(units):
            t = self.token_counter.count(unit)
            if total + t > self.overlap_tokens and seed:
                break
            seed.insert(0, unit)
            total += t
        return seed

    def _hard_split(self, text: str) -> list[str]:
        words = text.split()
        out, cur = [], []

        for word in words:
            candidate = " ".join(cur + [word])
            if cur and self.token_counter.count(candidate) > self.max_tokens:
                out.append(" ".join(cur))
                cur = [word]
            else:
                cur.append(word)

        if cur:
            out.append(" ".join(cur))
        return out

    def merge_small_chunks(self, pieces: list[str]) -> list[str]:
        merged = []
        buffer = ""

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            if not buffer:
                buffer = piece
                continue

            if self.token_counter.count(buffer) < self.min_chunk_tokens:
                candidate = buffer + "\n\n" + piece
                if self.token_counter.count(candidate) <= self.max_tokens:
                    buffer = candidate
                    continue
                merged.append(buffer)
                buffer = piece
            else:
                merged.append(buffer)
                buffer = piece

        if buffer:
            merged.append(buffer)

        if len(merged) >= 2 and self.token_counter.count(merged[-1]) < self.min_chunk_tokens:
            candidate = merged[-2] + "\n\n" + merged[-1]
            if self.token_counter.count(candidate) <= self.max_tokens:
                merged[-2] = candidate
                merged.pop()

        return merged


# ---------------------------------------------------------------------------
# Document readers
# ---------------------------------------------------------------------------

def extract_pdf_epub_sections(
    path: str,
    author: str,
    title: str,
    token_counter: TokenCounter,
) -> list[Section]:
    sections: list[Section] = []
    doc_id = make_doc_id(path, author, title)
    doc = pymupdf.open(path)

    try:
        if Path(path).suffix.lower() == ".pdf":
            reject, info = reject_scanned_pdf(doc)
            if reject:
                print("reject_pdf_scanned", path, json.dumps(info))
                return []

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