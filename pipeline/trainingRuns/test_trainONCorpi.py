"""Tests for the JSONL loading and splitting in trainONCorpi."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import trainONCorpi as t  # noqa: E402
from constants import EOT, tokenizer  # noqa: E402


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_load_jsonl_texts_reads_text_field(tmp_path: Path):
    path = write_jsonl(
        tmp_path / "c.jsonl",
        [{"text": "first", "author": "a"}, {"text": "second", "author": "b"}],
    )
    assert t.load_jsonl_texts(path) == ["first", "second"]


def test_load_jsonl_texts_skips_blank_and_malformed_lines(tmp_path: Path):
    path = tmp_path / "c.jsonl"
    path.write_text(
        '{"text": "keep one"}\n'
        "\n"
        "{not valid json\n"
        '{"text": "   "}\n'
        '{"text": "keep two"}\n',
        encoding="utf-8",
    )
    assert t.load_jsonl_texts(path) == ["keep one", "keep two"]


def test_load_jsonl_texts_honours_alternate_field(tmp_path: Path):
    path = write_jsonl(tmp_path / "c.jsonl", [{"content": "body text"}])
    assert t.load_jsonl_texts(path, text_field="content") == ["body text"]


def test_split_holds_out_requested_fraction_and_loses_no_records(tmp_path: Path):
    texts = [f"document number {i}" for i in range(100)]
    train_ids, val_ids = t.createSetForLoaderJsonl(texts, val_fraction=0.1, seed=42)

    train_text = tokenizer.decode(train_ids)
    val_text = tokenizer.decode(val_ids)
    assert train_text.count("document number") == 90
    assert val_text.count("document number") == 10


def test_split_is_reproducible_for_a_seed_and_varies_across_seeds():
    texts = [f"document number {i}" for i in range(100)]
    a = t.createSetForLoaderJsonl(texts, seed=7)
    b = t.createSetForLoaderJsonl(texts, seed=7)
    c = t.createSetForLoaderJsonl(texts, seed=8)
    assert a == b
    assert a != c


def test_split_separates_documents_with_eot():
    # enough documents that the 10% holdout still leaves several in training
    texts = [f"document number {i}" for i in range(20)]
    train_ids, _ = t.createSetForLoaderJsonl(texts, seed=1)
    eot_id = tokenizer.encode(EOT, allowed_special={EOT})[0]
    assert train_ids.count(eot_id) >= 18
