"""
retrieval/retriever.py — Hybrid retrieval pipeline.
"""

import logging
import os
import pickle
import re
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from retrieval.schemas import RetrievedChunk, RetrievalResult

load_dotenv()
logger = logging.getLogger(__name__)

OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60


def _rrf_score(rank: int, k: int = RRF_K) -> float:
    return 1.0 / (k + rank)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _embed_query(text: str) -> list[float]:
    import ollama
    response = ollama.embeddings(model=OLLAMA_EMBED_MODEL, prompt=text)
    return response["embedding"]


class HybridRetriever:
    def __init__(
        self,
        qdrant_url: str = None,
        collection: str = None,
        bm25_index_path: str = None,
        top_k: int = 5,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rerank: bool = True,
    ):
        self.qdrant_url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.collection = collection or os.getenv("QDRANT_COLLECTION", "pdf_qa")
        self.bm25_index_path = Path(
            bm25_index_path or os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl")
        )
        self.top_k = top_k
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rerank = rerank

        logger.info("Connecting to Qdrant at %s...", self.qdrant_url)
        self._qdrant = QdrantClient(url=self.qdrant_url)

        self._bm25: Optional[BM25Okapi] = None
        self._bm25_corpus: list[list[str]] = []
        self._bm25_chunk_ids: list[str] = []
        self._load_bm25()

        self._reranker = None
        if self.rerank:
            self._load_reranker()

    def _load_bm25(self) -> None:
        if not self.bm25_index_path.exists():
            logger.warning("BM25 index not found at %s — sparse search disabled.", self.bm25_index_path)
            return
        logger.info("Loading BM25 index from %s...", self.bm25_index_path)
        with open(self.bm25_index_path, "rb") as f:
            data = pickle.load(f)
        self._bm25_corpus = data["corpus"]
        self._bm25_chunk_ids = data["chunk_ids"]
        self._bm25 = BM25Okapi(self._bm25_corpus)
        logger.info("BM25 index loaded (%d docs).", len(self._bm25_corpus))

    def _load_reranker(self) -> None:
        try:
            from rerankers import Reranker
            logger.info("Loading reranker (%s)...", RERANK_MODEL)
            self._reranker = Reranker(RERANK_MODEL, model_type="cross-encoder")
            logger.info("Reranker ready.")
        except Exception as e:
            logger.warning("Reranker failed to load (%s) — reranking disabled.", e)
            self._reranker = None

    def retrieve(self, query: str, top_k: int = None) -> RetrievalResult:
        top_k = top_k or self.top_k
        result = RetrievalResult(query=query, chunks=[])

        t0 = time.perf_counter()
        dense_hits = self._dense_search(query, k=self.dense_top_k)
        result.t_dense = time.perf_counter() - t0
        logger.info("Dense search: %d hits  (%.2fs)", len(dense_hits), result.t_dense)

        t1 = time.perf_counter()
        sparse_hits = self._sparse_search(query, k=self.sparse_top_k)
        result.t_sparse = time.perf_counter() - t1
        logger.info("Sparse search: %d hits  (%.2fs)", len(sparse_hits), result.t_sparse)

        t2 = time.perf_counter()
        fused = self._rrf_fuse(dense_hits, sparse_hits)
        result.t_fusion = time.perf_counter() - t2
        logger.info("After RRF fusion: %d unique chunks  (%.2fs)", len(fused), result.t_fusion)

        if self._reranker and fused:
            t3 = time.perf_counter()
            fused = self._rerank(query, fused, top_k=top_k)
            result.t_rerank = time.perf_counter() - t3
            logger.info("After reranking: %d chunks  (%.2fs)", len(fused), result.t_rerank)
        else:
            fused = sorted(fused, key=lambda c: c.rrf_score, reverse=True)[:top_k]

        result.chunks = fused
        return result

    def _dense_search(self, query: str, k: int) -> list[RetrievedChunk]:
        query_vector = _embed_query(query)
        hits = self._qdrant.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=k,
            with_payload=True,
        ).points
        chunks = []
        for hit in hits:
            p = hit.payload or {}
            chunks.append(RetrievedChunk(
                chunk_id=p.get("chunk_id", str(hit.id)),
                text=p.get("text", ""),
                doc_id=p.get("doc_id", ""),
                source_file=p.get("source_file", p.get("doc_id", "")),
                page_number=p.get("page_num", p.get("page_number", 0)),
                chunk_index=p.get("chunk_index", 0),
                dense_score=float(hit.score),
                metadata=p,
            ))
        return chunks

    def _sparse_search(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._bm25 is None or not self._bm25_corpus:
            return []
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        chunks = []
        for corpus_idx in top_indices:
            if scores[corpus_idx] <= 0:
                break
            chunk_id = self._bm25_chunk_ids[corpus_idx]
            text = " ".join(self._bm25_corpus[corpus_idx])
            chunks.append(RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                doc_id="",
                source_file="",
                page_number=0,
                chunk_index=corpus_idx,
                sparse_score=float(scores[corpus_idx]),
            ))
        return chunks

    def _rrf_fuse(self, dense_hits, sparse_hits):
        scores: dict[str, float] = {}
        merged: dict[str, RetrievedChunk] = {}
        for rank, chunk in enumerate(dense_hits, start=1):
            cid = chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank)
            merged[cid] = chunk
        for rank, chunk in enumerate(sparse_hits, start=1):
            cid = chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank)
            if cid not in merged:
                merged[cid] = chunk
            else:
                merged[cid].sparse_score = chunk.sparse_score
        for cid, chunk in merged.items():
            chunk.rrf_score = scores[cid]
        return list(merged.values())

    def _rerank(self, query, chunks, top_k):
        texts = [c.text for c in chunks]
        results = self._reranker.rank(query=query, docs=texts)
        scored = []
        for r in results.results:
            chunk = chunks[r.doc_id]
            chunk.rerank_score = float(r.score)
            scored.append((chunk.rerank_score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:top_k]]