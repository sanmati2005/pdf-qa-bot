"""
retrieve.py — CLI to test the Phase 2 hybrid retrieval pipeline.

Usage:
    python retrieve.py "What is Veeresh's work experience?"
    python retrieve.py "skills" --top-k 3 --no-rerank
    python retrieve.py "education" --collection pdf_qa --verbose
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from retrieval.retriever import HybridRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Query the hybrid RAG retrieval pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("query", help="Natural language query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to return")
    parser.add_argument("--collection", default=None, help="Qdrant collection (default: from .env)")
    parser.add_argument("--qdrant-url", default=None, help="Qdrant URL (default: from .env)")
    parser.add_argument("--no-rerank", action="store_true", help="Skip cross-encoder reranking")
    parser.add_argument("--verbose", action="store_true", help="Show full chunk text")
    args = parser.parse_args()

    # Init retriever
    retriever = HybridRetriever(
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        top_k=args.top_k,
        rerank=not args.no_rerank,
    )

    print(f"\n{'─'*60}")
    print(f"  Query : {args.query}")
    print(f"  Top-K : {args.top_k}  |  Rerank: {not args.no_rerank}")
    print(f"{'─'*60}\n")

    result = retriever.retrieve(args.query, top_k=args.top_k)

    for i, chunk in enumerate(result.chunks, start=1):
        print(f"[{i}] Score: {chunk.final_score:.4f}  |  "
              f"File: {chunk.source_file}  |  Page: {chunk.page_number}")
        print(f"     dense={chunk.dense_score:.3f}  "
              f"sparse={chunk.sparse_score:.3f}  "
              f"rrf={chunk.rrf_score:.4f}  "
              f"rerank={chunk.rerank_score:.4f}")

        if args.verbose:
            print(f"\n     {chunk.text}\n")
        else:
            preview = chunk.text[:200].replace("\n", " ")
            print(f"     {preview}…\n")

    print(f"{'─'*60}")
    print(f"  Timing  dense={result.t_dense:.2f}s  sparse={result.t_sparse:.2f}s  "
          f"fusion={result.t_fusion:.3f}s  rerank={result.t_rerank:.2f}s  "
          f"total={result.total_time:.2f}s")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()
