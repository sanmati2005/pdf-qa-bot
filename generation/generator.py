"""
generation/generator.py — LLM answer generation using Ollama.
"""

import logging
import os
import time
from dataclasses import dataclass, field

import ollama
from dotenv import load_dotenv

from retrieval.schemas import RetrievalResult, RetrievedChunk

load_dotenv()
logger = logging.getLogger(__name__)

OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided context chunks.

Rules:
- Answer ONLY using information from the context below.
- If the context does not contain enough information, say: "I don't have enough information in the provided documents to answer that."
- Be concise and accurate.
- When relevant, mention which part of the document the information comes from (e.g. page number).
- Do NOT make up information.
"""


@dataclass
class GenerationResult:
    query: str
    answer: str
    chunks_used: list[RetrievedChunk]
    model: str
    t_generate: float = 0.0

    def __repr__(self) -> str:
        return (
            f"GenerationResult(query={self.query!r}, "
            f"model={self.model!r}, "
            f"t_generate={self.t_generate:.2f}s)"
        )


class Generator:
    def __init__(
        self,
        model: str = None,
        max_chunks: int = 5,
        temperature: float = 0.0,
    ):
        self.model = model or OLLAMA_LLM_MODEL
        self.max_chunks = max_chunks
        self.temperature = temperature
        logger.info("Generator ready (model=%s, max_chunks=%d)", self.model, self.max_chunks)

    def generate(self, retrieval_result: RetrievalResult) -> GenerationResult:
        chunks = retrieval_result.chunks[: self.max_chunks]
        context = self._build_context(chunks)
        prompt = self._build_prompt(retrieval_result.query, context)

        logger.info("Generating answer with %s (%d chunks)...", self.model, len(chunks))
        t0 = time.perf_counter()

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            options={"temperature": self.temperature},
        )

        t_generate = time.perf_counter() - t0
        answer = response["message"]["content"].strip()
        logger.info("Generated in %.2fs", t_generate)

        return GenerationResult(
            query=retrieval_result.query,
            answer=answer,
            chunks_used=chunks,
            model=self.model,
            t_generate=t_generate,
        )

    def generate_from_query(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> GenerationResult:
        from retrieval.schemas import RetrievalResult
        mock_result = RetrievalResult(query=query, chunks=chunks)
        return self.generate(mock_result)

    def _build_context(self, chunks: list[RetrievedChunk]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            source = chunk.source_file or chunk.doc_id or "unknown"
            page = chunk.page_number or "?"
            score = round(chunk.final_score, 4)
            parts.append(
                f"[Chunk {i} | Source: {source} | Page: {page} | Score: {score}]\n"
                f"{chunk.text.strip()}"
            )
        return "\n\n---\n\n".join(parts)

    def _build_prompt(self, query: str, context: str) -> str:
        return (
            f"Context:\n\n{context}\n\n"
            f"---\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )