"""
retrieval/schemas.py — Data models for the retrieval pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RetrievedChunk:
    """A single chunk returned from retrieval, before or after reranking."""

    chunk_id: str                  # Qdrant point ID (str UUID)
    text: str                      # Raw chunk text
    doc_id: str                    # Source document ID
    source_file: str               # Original PDF filename
    page_number: int               # 1-based page number
    chunk_index: int               # Position within document

    # Scores (set at different pipeline stages)
    dense_score: float = 0.0       # Cosine similarity from Qdrant
    sparse_score: float = 0.0      # BM25 score
    rrf_score: float = 0.0         # Reciprocal Rank Fusion score
    rerank_score: float = 0.0      # Cross-encoder rerank score (final)

    # Optional metadata
    metadata: dict = field(default_factory=dict)

    @property
    def final_score(self) -> float:
        """The best available score at the current pipeline stage."""
        if self.rerank_score:
            return self.rerank_score
        if self.rrf_score:
            return self.rrf_score
        return self.dense_score


@dataclass
class RetrievalResult:
    """Full result returned by the retriever for a single query."""

    query: str
    chunks: list[RetrievedChunk]

    # Timing breakdown (seconds)
    t_dense: float = 0.0
    t_sparse: float = 0.0
    t_fusion: float = 0.0
    t_rerank: float = 0.0

    @property
    def total_time(self) -> float:
        return self.t_dense + self.t_sparse + self.t_fusion + self.t_rerank

    def __repr__(self) -> str:
        return (
            f"RetrievalResult(query={self.query!r}, "
            f"chunks={len(self.chunks)}, "
            f"total_time={self.total_time:.2f}s)"
        )
