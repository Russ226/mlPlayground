from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from corpusConstants import IDEM_RE, YEAR_PAREN_RE, HEADING_RE, WORD_RE, REPEATED_CHAR_RE, SPACED_LETTERS_RE, PAGE_LABEL_RE, TOC_DOTS_RE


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


def is_header_or_footer(block: "RawBlock", page_height: float | None) -> bool:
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
