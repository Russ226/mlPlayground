from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from sentence_transformers import CrossEncoder
from .hybrid_retrieval import HybridIndex


@dataclass
class ExpandedHit:
    chunk_id: str
    doc_id: str
    title: str
    author: str
    source: str
    page_start: int | None
    section_type: str
    text: str
    stage: str
    hybrid_score: float | None = None
    rerank_score: float | None = None
    rank: int | None = None
    anchor_chunk_id: str | None = None


class RerankExpandPipeline:
    def __init__(self, index_dir: str, reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.index = HybridIndex.load(index_dir)
        self.reranker_model = reranker_model
        self.reranker = None
        self.by_chunk_id = {r["chunk_id"]: r for r in self.index.records}

    def _get_reranker(self):
        if CrossEncoder is None:
            raise RuntimeError("sentence-transformers is not installed. pip install sentence-transformers")
        if self.reranker is None:
            self.reranker = CrossEncoder(self.reranker_model)
        return self.reranker

    def hybrid_candidates(self, query: str, top_k: int, bm25_k: int, dense_k: int, rrf_k: int):
        return self.index.search_hybrid(query, top_k=top_k, bm25_k=bm25_k, dense_k=dense_k, rrf_k=rrf_k)

    def rerank(self, query: str, hits: list, top_k: int | None = None) -> list[ExpandedHit]:
        reranker = self._get_reranker()
        passages = [h.text for h in hits]
        ranked = reranker.rank(query, passages)
        out = []
        for new_rank, item in enumerate(ranked, start=1):
            src = hits[item["corpus_id"]]
            out.append(ExpandedHit(
                chunk_id=src.chunk_id,
                doc_id=src.doc_id,
                title=src.title,
                author=src.author,
                source=src.source,
                page_start=src.page_start,
                section_type=src.section_type,
                text=src.text,
                stage="reranked",
                hybrid_score=src.rrf_score,
                rerank_score=float(item["score"]),
                rank=new_rank,
                anchor_chunk_id=src.chunk_id,
            ))
        if top_k is not None:
            out = out[:top_k]
        return out

    def expand_neighbors(self, hits: list[ExpandedHit], window: int = 1, keep_anchor: bool = True) -> list[ExpandedHit]:
        expanded: list[ExpandedHit] = []
        seen = set()
        for hit in hits:
            anchor_id = hit.chunk_id
            if keep_anchor and anchor_id not in seen:
                expanded.append(hit)
                seen.add(anchor_id)
            current = self.by_chunk_id.get(anchor_id)
            if not current:
                continue

            prev_id = current.get("prev_chunk_id")
            steps = 0
            while prev_id and steps < window:
                rec = self.by_chunk_id.get(prev_id)
                if not rec:
                    break
                if rec["chunk_id"] not in seen:
                    expanded.append(ExpandedHit(
                        chunk_id=rec["chunk_id"],
                        doc_id=rec["doc_id"],
                        title=rec["title"],
                        author=rec["author"],
                        source=rec["source"],
                        page_start=rec.get("page_start"),
                        section_type=rec["section_type"],
                        text=rec["text"],
                        stage="neighbor-prev",
                        hybrid_score=hit.hybrid_score,
                        rerank_score=hit.rerank_score,
                        rank=hit.rank,
                        anchor_chunk_id=anchor_id,
                    ))
                    seen.add(rec["chunk_id"])
                prev_id = rec.get("prev_chunk_id")
                steps += 1

            next_id = current.get("next_chunk_id")
            steps = 0
            while next_id and steps < window:
                rec = self.by_chunk_id.get(next_id)
                if not rec:
                    break
                if rec["chunk_id"] not in seen:
                    expanded.append(ExpandedHit(
                        chunk_id=rec["chunk_id"],
                        doc_id=rec["doc_id"],
                        title=rec["title"],
                        author=rec["author"],
                        source=rec["source"],
                        page_start=rec.get("page_start"),
                        section_type=rec["section_type"],
                        text=rec["text"],
                        stage="neighbor-next",
                        hybrid_score=hit.hybrid_score,
                        rerank_score=hit.rerank_score,
                        rank=hit.rank,
                        anchor_chunk_id=anchor_id,
                    ))
                    seen.add(rec["chunk_id"])
                next_id = rec.get("next_chunk_id")
                steps += 1
        return expanded


def search_command(args: argparse.Namespace) -> None:
    pipe = RerankExpandPipeline(args.index_dir, reranker_model=args.reranker_model)
    initial_hits = pipe.hybrid_candidates(
        query=args.query,
        top_k=args.candidate_k,
        bm25_k=args.bm25_k,
        dense_k=args.dense_k,
        rrf_k=args.rrf_k,
    )
    reranked = pipe.rerank(args.query, initial_hits, top_k=args.rerank_top_k)
    expanded = pipe.expand_neighbors(reranked, window=args.neighbor_window, keep_anchor=True)

    result = {
        "query": args.query,
        "candidate_k": args.candidate_k,
        "rerank_top_k": args.rerank_top_k,
        "neighbor_window": args.neighbor_window,
        "results": [asdict(x) for x in expanded],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid retrieval + cross-encoder rerank + neighbor expansion")
    parser.add_argument("--index-dir", default="output/hybrid_index")
    parser.add_argument("--query", required=True)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--rerank-top-k", type=int, default=10)
    parser.add_argument("--neighbor-window", type=int, default=1)
    parser.add_argument("--bm25-k", type=int, default=50)
    parser.add_argument("--dense-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()
    search_command(args)


if __name__ == "__main__":
    main()
