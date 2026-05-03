"""
embedder.py — Embeds chunks using Ollama (nomic-embed-text) + BM25.
Fully local, no API key needed.
"""

import logging
import os
import pickle
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_qa")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
BM25_INDEX_PATH = Path(os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl"))
EMBED_DIM = 768  # nomic-embed-text dimension


@dataclass
class IndexStats:
    doc_id: str
    chunks_indexed: int
    collection: str
    embed_model: str


class Embedder:
    def __init__(
        self,
        qdrant_url: str = DEFAULT_QDRANT_URL,
        collection: str = DEFAULT_COLLECTION,
        bm25_path: Path = BM25_INDEX_PATH,
        batch_size: int = 32,
    ):
        self.collection = collection
        self.bm25_path = Path(bm25_path)
        self.batch_size = batch_size
        self._qdrant = None
        self._qdrant_url = qdrant_url

        self._bm25_corpus: list[list[str]] = []
        self._bm25_chunk_ids: list[str] = []
        self._bm25_index = None

        self._load_bm25_index()

    def index_document(self, chunks, collection: Optional[str] = None) -> IndexStats:
        col = collection or self.collection
        if not chunks:
            return IndexStats(doc_id="", chunks_indexed=0, collection=col, embed_model=OLLAMA_EMBED_MODEL)

        doc_id = chunks[0].doc_id
        texts = [c.text for c in chunks]

        logger.info(f"Embedding {len(chunks)} chunks for '{doc_id}'...")
        embeddings = self._embed_texts(texts)
        self._upsert_to_qdrant(chunks, embeddings, col)
        self._update_bm25(chunks)

        logger.info(f"Indexed {len(chunks)} chunks → Qdrant '{col}' + BM25")
        return IndexStats(doc_id=doc_id, chunks_indexed=len(chunks), collection=col, embed_model=OLLAMA_EMBED_MODEL)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_texts([text])[0]

    def get_bm25_scores(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        if self._bm25_index is None:
            return []
        tokens = self._tokenize(query)
        scores = self._bm25_index.get_scores(tokens)
        ranked = sorted(zip(self._bm25_chunk_ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        import ollama
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            for text in batch:
                response = ollama.embeddings(model=OLLAMA_EMBED_MODEL, prompt=text)
                all_embeddings.append(response["embedding"])
            logger.debug(f"Embedded batch {i // self.batch_size + 1}")
        return all_embeddings

    def _get_qdrant(self):
        if self._qdrant is None:
            from qdrant_client import QdrantClient
            self._qdrant = QdrantClient(url=self._qdrant_url)
        return self._qdrant

    def _ensure_collection(self, collection: str):
        from qdrant_client.models import VectorParams, Distance
        client = self._get_qdrant()
        existing = [c.name for c in client.get_collections().collections]
        if collection not in existing:
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            )
            logger.info(f"Created collection '{collection}'")

    def _upsert_to_qdrant(self, chunks, embeddings, collection):
        from qdrant_client.models import PointStruct
        self._ensure_collection(collection)
        client = self._get_qdrant()
        points = []
        for chunk, vector in zip(chunks, embeddings):
            payload = {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "page_num": chunk.page_num,
                "chunk_index": chunk.chunk_index,
                "char_offset": chunk.char_offset,
                "token_estimate": chunk.token_estimate,
                "section_heading": chunk.section_heading,
                **chunk.metadata,
            }
            points.append(PointStruct(
                id=int(chunk.chunk_id[:16], 16),
                vector=vector,
                payload=payload,
            ))
        for i in range(0, len(points), self.batch_size):
            client.upsert(collection_name=collection, points=points[i:i + self.batch_size])

    def _tokenize(self, text: str) -> list[str]:
        import re
        return re.findall(r"\b\w+\b", text.lower())

    def _update_bm25(self, chunks):
        for chunk in chunks:
            self._bm25_corpus.append(self._tokenize(chunk.text))
            self._bm25_chunk_ids.append(chunk.chunk_id)
        self._rebuild_bm25()
        self._save_bm25_index()

    def _rebuild_bm25(self):
        if not self._bm25_corpus:
            return
        from rank_bm25 import BM25Okapi
        self._bm25_index = BM25Okapi(self._bm25_corpus)

    def _load_bm25_index(self):
        if not self.bm25_path.exists():
            return
        try:
            with open(self.bm25_path, "rb") as f:
                data = pickle.load(f)
            self._bm25_corpus = data["corpus"]
            self._bm25_chunk_ids = data["chunk_ids"]
            self._rebuild_bm25()
        except Exception as e:
            logger.warning(f"Could not load BM25 index: {e}")

    def _save_bm25_index(self):
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.bm25_path, "wb") as f:
            pickle.dump({"corpus": self._bm25_corpus, "chunk_ids": self._bm25_chunk_ids}, f)