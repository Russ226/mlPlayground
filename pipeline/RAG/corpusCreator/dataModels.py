from dataclasses import dataclass
from corpusConstants import SENTENCE_SPLIT_RE
from textCleanup import clean_prose
import tiktoken
import re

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

            if cur and self.token_counter.count("\n\n".join(cur + [unit])) > self.max_tokens:
                out.append("\n\n".join(cur).strip())
                cur, cur_tokens = [], 0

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
