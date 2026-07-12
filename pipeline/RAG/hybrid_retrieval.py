from __future__ import annotations

import argparse
import json
import math
import pickle
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import numpy as np

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    score: float
    source: str
    title: str
    author: str
    page_start: int | None
    section_type: str
    text: str
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None


class HybridIndex:
    def __init__(self, records: list[dict], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.records = records
        self.model_name = model_name
        self.texts = [r["text"] for r in records]
        self.chunk_ids = [r["chunk_id"] for r in records]
        self.tokenized_texts = [self.tokenize(r["text"]) for r in records]
        self.bm25 = None
        self.embedding_model = None
        self.embeddings = None

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]

    def build_bm25(self) -> None:
        if BM25Okapi is None:
            raise RuntimeError("rank_bm25 is not installed. pip install rank-bm25")
        self.bm25 = BM25Okapi(self.tokenized_texts)

    def build_dense(self, batch_size: int = 64, normalize: bool = True) -> None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed. pip install sentence-transformers")
        self.embedding_model = SentenceTransformer(self.model_name)
        embs = self.embedding_model.encode(
            self.texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        self.embeddings = np.asarray(embs, dtype=np.float32)
        if not normalize:
            self.embeddings = self._l2_normalize(self.embeddings)

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return x / norms

    def save(self, out_dir: str) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "records.jsonl", "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(out / "bm25.pkl", "wb") as f:
            pickle.dump(self.bm25, f)
        np.save(out / "dense_embeddings.npy", self.embeddings)
        meta = {
            "model_name": self.model_name,
            "count": len(self.records),
            "dim": int(self.embeddings.shape[1]) if self.embeddings is not None else None,
        }
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: str) -> "HybridIndex":
        p = Path(index_dir)
        records = []
        with open(p / "records.jsonl", encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        obj = cls(records, model_name=meta["model_name"])
        with open(p / "bm25.pkl", "rb") as f:
            obj.bm25 = pickle.load(f)
        obj.embeddings = np.load(p / "dense_embeddings.npy")
        return obj

    def search_bm25(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        if self.bm25 is None:
            raise RuntimeError("BM25 index is not built")
        q = self.tokenize(query)
        scores = self.bm25.get_scores(q)
        idx = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]

    def search_dense(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        if self.embeddings is None:
            raise RuntimeError("Dense index is not built")
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed")
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.model_name)
        q = self.embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        sims = self.embeddings @ q[0]
        idx = np.argsort(sims)[::-1][:top_k]
        return [(int(i), float(sims[i])) for i in idx]

    def search_hybrid(self, query: str, top_k: int = 10, bm25_k: int = 30, dense_k: int = 30, rrf_k: int = 60) -> list[SearchHit]:
        bm25_hits = self.search_bm25(query, top_k=bm25_k)
        dense_hits = self.search_dense(query, top_k=dense_k)

        bm25_rank = {idx: rank + 1 for rank, (idx, _) in enumerate(bm25_hits)}
        dense_rank = {idx: rank + 1 for rank, (idx, _) in enumerate(dense_hits)}
        bm25_scores = {idx: score for idx, score in bm25_hits}
        dense_scores = {idx: score for idx, score in dense_hits}

        fused = defaultdict(float)
        for idx, rank in bm25_rank.items():
            fused[idx] += 1.0 / (rrf_k + rank)
        for idx, rank in dense_rank.items():
            fused[idx] += 1.0 / (rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        out = []
        for idx, score in ranked:
            rec = self.records[idx]
            out.append(SearchHit(
                chunk_id=rec["chunk_id"],
                doc_id=rec["doc_id"],
                score=float(score),
                source=rec["source"],
                title=rec["title"],
                author=rec["author"],
                page_start=rec.get("page_start"),
                section_type=rec["section_type"],
                text=rec["text"],
                bm25_score=bm25_scores.get(idx),
                dense_score=dense_scores.get(idx),
                rrf_score=float(score),
            ))
        return out


def load_records(corpus_jsonl: str) -> list[dict]:
    records = []
    with open(corpus_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_command(args: argparse.Namespace) -> None:
    records = load_records(args.corpus)
    index = HybridIndex(records, model_name=args.model)
    index.build_bm25()
    index.build_dense(batch_size=args.batch_size)
    index.save(args.out_dir)
    print(json.dumps({
        "records": len(records),
        "out_dir": args.out_dir,
        "model": args.model,
    }, ensure_ascii=False))


def search_command(args: argparse.Namespace) -> None:
    index = HybridIndex.load(args.index_dir)
    hits = index.search_hybrid(
        args.query,
        top_k=args.top_k,
        bm25_k=args.bm25_k,
        dense_k=args.dense_k,
        rrf_k=args.rrf_k,
    )
    for hit in hits:
        print(json.dumps(asdict(hit), ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and query a hybrid BM25 + dense retrieval index")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build hybrid index from corpus.jsonl")
    p_build.add_argument("--corpus", default="output/corpus.jsonl")
    p_build.add_argument("--out-dir", default="output/hybrid_index")
    p_build.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_build.add_argument("--batch-size", type=int, default=64)
    p_build.set_defaults(func=build_command)

    p_search = sub.add_parser("search", help="Search hybrid index")
    p_search.add_argument("--index-dir", default="output/hybrid_index")
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--top-k", type=int, default=10)
    p_search.add_argument("--bm25-k", type=int, default=30)
    p_search.add_argument("--dense-k", type=int, default=30)
    p_search.add_argument("--rrf-k", type=int, default=60)
    p_search.set_defaults(func=search_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
