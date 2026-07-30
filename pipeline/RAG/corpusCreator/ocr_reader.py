from __future__ import annotations

import os
import re
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import fitz
import torch
from transformers import AutoModel, AutoTokenizer
from dataModels import Section, TokenCounter, Chunk, RecursiveChunker

from textCleanup import (
    clean_prose,
    repair_text,
    split_bibliography_entries,
    expand_idem,
    looks_like_bibliography,
    make_doc_id,
    guess_heading,
    score_text_quality,
    is_good_text,
)

MODEL_NAME = "baidu/Unlimited-OCR"

_REF_RE = re.compile(r"<\|ref\|>(.*?)<\|/ref\|>", re.DOTALL)
_DET_LINE_RE = re.compile(r"<\|det\|>([^<\s]+)(?:\s*\[[^\]]*\])?\s*<\|/det\|>(.*)", re.DOTALL)


@dataclass
class OCRDocument:
    source: str
    pages: list[str]
    full_text: str
    meta: dict


_model = None
_tokenizer = None


def get_ocr_model():
    global _model, _tokenizer
    if _model is None or _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        _model = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
        )
        _model = _model.eval().cuda() if torch.cuda.is_available() else _model.eval()
    return _model, _tokenizer


def pdf_to_images(pdf_path: str, dpi: int = 300) -> list[str]:
    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_ocr_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    paths = []
    try:
        for i, page in enumerate(doc):
            out = os.path.join(tmp_dir, f"page_{i+1:04d}.png")
            page.get_pixmap(matrix=mat).save(out)
            paths.append(out)
    finally:
        doc.close()
    return paths


def unwrap_ref_tokens(raw: str) -> str:
    if "<|ref|>" not in raw:
        return raw
    parts = _REF_RE.findall(raw)
    if parts:
        return "\n".join(p.strip() for p in parts if p.strip()).strip()
    return raw


def remove_det_tokens(raw: str) -> str:
    blocks = []
    cur = None

    for line in raw.splitlines():
        line = line.rstrip()
        if not line:
            continue

        m = _DET_LINE_RE.match(line)
        if m:
            category, content = m.group(1).strip(), m.group(2).strip()
            if category == "image":
                continue
            if cur is not None:
                blocks.append(cur)
            cur = [content] if content else []
            continue

        if cur is None:
            cur = []
        cur.append(line)

    if cur is not None:
        blocks.append(cur)

    return "\n\n".join("\n".join(b) for b in blocks).strip()


def clean_ocr_output(raw: str) -> str:
    text = unwrap_ref_tokens(raw)
    text = remove_det_tokens(text)
    text = repair_text(text)
    text = clean_prose(text)
    return text.strip()


def split_ocr_pages(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    candidates = re.split(r"\n(?=#+\s*Page\s+\d+\b)", text)
    if len(candidates) > 1:
        return [c.strip() for c in candidates if c.strip()]
    return [text]


def ocr_pdf_to_markdown(pdf_path: str, output_dir: str | None = None, dpi: int = 300) -> OCRDocument:
    model, tokenizer = get_ocr_model()
    image_files = pdf_to_images(pdf_path, dpi=dpi)

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="unlimited_ocr_out_")

    result = model.infer_multi(
        tokenizer,
        prompt="<image>Multi page parsing.",
        image_files=image_files,
        output_path=output_dir,
        image_size=1024,
        max_length=32768,
        no_repeat_ngram_size=35,
        ngram_window=1024,
        save_results=True,
    )

    raw_text = result if isinstance(result, str) else str(result)
    clean_text = clean_ocr_output(raw_text)
    pages = split_ocr_pages(clean_text)

    return OCRDocument(
        source=pdf_path,
        pages=pages,
        full_text=clean_text,
        meta={
            "engine": "baidu/Unlimited-OCR",
            "dpi": dpi,
            "page_count": len(image_files),
            "output_dir": output_dir,
        },
    )


def ocr_text_to_sections( path: str, author: str, title: str, ocr_doc: OCRDocument,) -> list[Section]:
    sections: list[Section] = []
    doc_id = make_doc_id(path, author, title)

    page_texts = ocr_doc.pages if ocr_doc.pages else [ocr_doc.full_text]

    for page_num, raw in enumerate(page_texts, start=1):
        text = repair_text(raw)
        text = clean_prose(text)
        if not text:
            continue

        q = score_text_quality(text)
        if not is_good_text(text, min_score=0.35, min_words=12):
            continue

        if looks_like_bibliography(text):
            entries = expand_idem(split_bibliography_entries(text))
            sections.append(
                Section(
                    doc_id=doc_id,
                    author=author,
                    title=title,
                    source=path,
                    file_type=Path(path).suffix.lower(),
                    page=page_num,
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
                    page=page_num,
                    section_type="prose",
                    text=text,
                    heading=guess_heading(text),
                    entries=None,
                    quality_score=q,
                )
            )

    return sections


def read_pdf_with_ocr_chunks( path: str, author: str, title: str, chunker: RecursiveChunker,) -> list[Chunk]:
    ocr_doc = ocr_pdf_to_markdown(path)
    sections = ocr_text_to_sections(path, author, title, ocr_doc)
    return sections_to_chunks(sections, chunker)