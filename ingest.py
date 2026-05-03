"""
ingest.py — CLI entry point for the full ingestion pipeline.

Usage:
    python ingest.py path/to/doc.pdf
    python ingest.py path/to/docs/          # ingest entire folder
    python ingest.py doc.pdf --collection my_collection --chunk-size 512

What it does:
    1. Parse PDF (auto-detects type, OCR if needed)
    2. Chunk with overlap + metadata
    3. Embed via BAAI/bge-small-en-v1.5 (local)
    4. Index dense vectors → Qdrant
    5. Index sparse BM25 → disk
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ingestion.parser import PDFParser
from ingestion.chunker import RecursiveChunker
from ingestion.embedder import Embedder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def ingest_file(
    pdf_path: Path,
    collection: str,
    chunk_size: int,
    overlap: int,
    embedder: Embedder,
    parser: PDFParser,
    chunker: RecursiveChunker,
) -> dict:
    """Run the full ingestion pipeline for a single PDF."""
    t0 = time.perf_counter()

    # Step 1: Parse
    logger.info(f"[1/3] Parsing: {pdf_path.name}")
    doc = parser.parse(pdf_path)
    t1 = time.perf_counter()
    logger.info(
        f"      → {doc.total_pages} pages | type={doc.pdf_type.value} | "
        f"{sum(len(p.text) for p in doc.pages):,} chars  ({t1-t0:.1f}s)"
    )

    # Step 2: Chunk
    logger.info(f"[2/3] Chunking (size={chunk_size}, overlap={overlap})")
    chunks = chunker.chunk_document(doc)
    t2 = time.perf_counter()
    logger.info(f"      → {len(chunks)} chunks  ({t2-t1:.1f}s)")

    if not chunks:
        logger.warning(f"No chunks produced for {pdf_path.name} — skipping index step")
        return {"file": str(pdf_path), "status": "skipped", "reason": "no chunks"}

    # Step 3: Embed + Index
    logger.info(f"[3/3] Embedding & indexing → '{collection}'")
    stats = embedder.index_document(chunks, collection=collection)
    t3 = time.perf_counter()
    logger.info(f"      → {stats.chunks_indexed} chunks indexed  ({t3-t2:.1f}s)")

    total = t3 - t0
    logger.info(f"Done: {pdf_path.name}  total={total:.1f}s\n")

    return {
        "file": str(pdf_path),
        "status": "ok",
        "doc_id": doc.doc_id,
        "pages": doc.total_pages,
        "pdf_type": doc.pdf_type.value,
        "chunks": stats.chunks_indexed,
        "elapsed_s": round(total, 2),
    }


def main():
    parser_cli = argparse.ArgumentParser(
        description="Ingest PDFs into the RAG pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_cli.add_argument("input", help="PDF file or folder of PDFs")
    parser_cli.add_argument("--collection", default="pdf_qa", help="Qdrant collection name")
    parser_cli.add_argument("--chunk-size", type=int, default=512, help="Target chunk size in tokens")
    parser_cli.add_argument("--overlap", type=int, default=64, help="Chunk overlap in tokens")
    parser_cli.add_argument("--no-ocr", action="store_true", help="Disable OCR for scanned pages")
    parser_cli.add_argument("--no-tables", action="store_true", help="Skip table extraction")
    parser_cli.add_argument("--qdrant-url", default="http://localhost:6333")
    args = parser_cli.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Path not found: {input_path}")
        sys.exit(1)

    # Collect PDF files
    if input_path.is_dir():
        pdf_files = sorted(input_path.glob("**/*.pdf"))
        if not pdf_files:
            logger.error(f"No PDF files found in {input_path}")
            sys.exit(1)
        logger.info(f"Found {len(pdf_files)} PDFs in {input_path}")
    else:
        if input_path.suffix.lower() != ".pdf":
            logger.error(f"File must be a .pdf: {input_path}")
            sys.exit(1)
        pdf_files = [input_path]

    # Initialize shared components (models load once)
    pdf_parser = PDFParser(
        ocr_enabled=not args.no_ocr,
        extract_tables=not args.no_tables,
    )
    chunker = RecursiveChunker(chunk_size=args.chunk_size, overlap=args.overlap)
    embedder = Embedder(qdrant_url=args.qdrant_url, collection=args.collection)

    # Process each file
    results = []
    for pdf_path in pdf_files:
        try:
            result = ingest_file(
                pdf_path=pdf_path,
                collection=args.collection,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                embedder=embedder,
                parser=pdf_parser,
                chunker=chunker,
            )
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to ingest {pdf_path.name}: {e}", exc_info=True)
            results.append({"file": str(pdf_path), "status": "error", "error": str(e)})

    # Summary
    ok = [r for r in results if r.get("status") == "ok"]
    skipped = [r for r in results if r.get("status") == "skipped"]
    errors = [r for r in results if r.get("status") == "error"]

    print(f"\n{'='*55}")
    print(f"  Ingestion complete")
    print(f"  OK:      {len(ok)}")
    print(f"  Skipped: {len(skipped)}")
    print(f"  Errors:  {len(errors)}")
    if ok:
        total_chunks = sum(r["chunks"] for r in ok)
        total_pages = sum(r["pages"] for r in ok)
        print(f"  Total pages indexed:  {total_pages}")
        print(f"  Total chunks indexed: {total_chunks}")
    if errors:
        print(f"\nErrors:")
        for e in errors:
            print(f"  {e['file']}: {e['error']}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
