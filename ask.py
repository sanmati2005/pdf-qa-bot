"""
ask.py — End-to-end RAG pipeline CLI (Phase 2 + Phase 3).

Usage:
    python ask.py "What are Veeresh's skills?"
    python ask.py "Where did Veeresh study?" --top-k 3
    python ask.py "What projects has Veeresh built?" --model llama3.1 --verbose
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from retrieval.retriever import HybridRetriever
from generation.generator import Generator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Ask a question about your ingested PDFs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("query", help="Your question")
    parser.add_argument("--top-k",     type=int, default=5,  help="Chunks to retrieve")
    parser.add_argument("--model",     default=None,         help="Ollama LLM model")
    parser.add_argument("--no-rerank", action="store_true",  help="Skip reranking")
    parser.add_argument("--verbose",   action="store_true",  help="Show retrieved chunks")
    parser.add_argument("--collection",default=None,         help="Qdrant collection")
    args = parser.parse_args()

    retriever = HybridRetriever(
        collection=args.collection,
        top_k=args.top_k,
        rerank=not args.no_rerank,
    )
    generator = Generator(model=args.model)

    print(f"\n{'═'*60}")
    print(f"  Question : {args.query}")
    print(f"{'═'*60}\n")

    retrieval = retriever.retrieve(args.query, top_k=args.top_k)

    if not retrieval.chunks:
        print("No relevant chunks found. Try ingesting more documents.")
        return

    if args.verbose:
        print(f"── Retrieved {len(retrieval.chunks)} chunks ──")
        for i, chunk in enumerate(retrieval.chunks, 1):
            print(f"  [{i}] score={chunk.final_score:.4f} | {chunk.source_file} p.{chunk.page_number}")
            print(f"      {chunk.text[:150].replace(chr(10), ' ')}…")
        print()

    result = generator.generate(retrieval)

    print(f"── Answer (via {result.model}) ──\n")
    print(result.answer)
    print(f"\n{'─'*60}")
    print(
        f"  Timing  retrieve={retrieval.total_time:.2f}s  "
        f"generate={result.t_generate:.2f}s  "
        f"total={retrieval.total_time + result.t_generate:.2f}s"
    )
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()