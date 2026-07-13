import re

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