"""
chunker.py — Semantic chunking with full metadata preservation.

Strategy: Recursive character splitting with sentence-boundary awareness.
Every chunk carries: doc_id, page_num, section_heading, chunk_index,
char_offset, and the original text for citation display.
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from ingestion.parser import ParsedDocument, PageContent

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str           # Stable hash: sha256(doc_id + char_offset)
    doc_id: str
    text: str               # Text to embed
    page_num: int           # Source page (1-indexed)
    chunk_index: int        # Position within document
    char_offset: int        # Start character offset in full document text
    token_estimate: int     # Rough token count (chars / 4)
    section_heading: str    # Nearest heading above this chunk (or "")
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        return (
            f"Chunk(id={self.chunk_id[:8]}..., page={self.page_num}, "
            f"tokens≈{self.token_estimate}, heading='{self.section_heading[:40]}')"
        )


class RecursiveChunker:
    """
    Recursive character-based chunker with sentence-boundary snapping.

    Split hierarchy (tries each separator in order until chunk fits):
      1. Double newline (paragraph boundary)
      2. Single newline
      3. Period + space (sentence boundary)
      4. Space (word boundary)
      5. Character (hard split, last resort)

    Each chunk overlaps with the previous by `overlap_chars` to preserve
    context across boundaries.
    """

    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 512,        # Target size in tokens
        overlap: int = 64,             # Overlap in tokens
        chars_per_token: float = 4.0, # Rough estimate; adjust per model
        min_chunk_size: int = 50,     # Discard chunks smaller than this (tokens)
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chars_per_token = chars_per_token
        self.min_chunk_size = min_chunk_size

        self.max_chars = int(chunk_size * chars_per_token)
        self.overlap_chars = int(overlap * chars_per_token)
        self.min_chars = int(min_chunk_size * chars_per_token)

    def chunk_document(self, doc: ParsedDocument) -> list[Chunk]:
        """
        Chunk an entire parsed document. Preserves page and heading metadata.

        Args:
            doc: ParsedDocument from parser.py

        Returns:
            Ordered list of Chunk objects ready for embedding.
        """
        all_chunks: list[Chunk] = []
        global_char_offset = 0

        for page in doc.pages:
            if not page.text.strip():
                global_char_offset += len(page.text) + 2  # account for page separator
                continue

            page_chunks = self._chunk_page(
                text=page.text,
                doc_id=doc.doc_id,
                page_num=page.page_num,
                global_char_offset=global_char_offset,
                doc_metadata=doc.metadata,
                page_metadata=page.metadata,
            )
            all_chunks.extend(page_chunks)
            global_char_offset += len(page.text) + 2  # +2 for "\n\n" separator

        # Re-index globally and assign stable chunk IDs
        for i, chunk in enumerate(all_chunks):
            chunk.chunk_index = i
            chunk.chunk_id = self._make_chunk_id(doc.doc_id, chunk.char_offset, i)

        logger.info(
            f"Chunked '{doc.doc_id}': {doc.total_pages} pages → {len(all_chunks)} chunks"
        )
        return all_chunks

    def _chunk_page(
        self,
        text: str,
        doc_id: str,
        page_num: int,
        global_char_offset: int,
        doc_metadata: dict,
        page_metadata: dict,
    ) -> list[Chunk]:
        """Split a single page's text into overlapping chunks."""
        raw_splits = self._recursive_split(text, self.SEPARATORS)
        merged = self._merge_splits(raw_splits)

        chunks = []
        local_offset = 0

        for split_text in merged:
            if len(split_text.strip()) < self.min_chars:
                local_offset += len(split_text)
                continue

            heading = self._detect_heading(text, local_offset)
            token_est = max(1, len(split_text) // int(self.chars_per_token))

            chunk = Chunk(
                chunk_id="",  # Set after global indexing
                doc_id=doc_id,
                text=split_text.strip(),
                page_num=page_num,
                chunk_index=0,   # Set after global indexing
                char_offset=global_char_offset + local_offset,
                token_estimate=token_est,
                section_heading=heading,
                metadata={
                    **doc_metadata,
                    **page_metadata,
                    "page_num": page_num,
                    "doc_id": doc_id,
                },
            )
            chunks.append(chunk)
            local_offset += len(split_text) - self.overlap_chars

        return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """
        Recursively split text using the separator hierarchy.
        Falls back to the next separator if chunks are still too large.
        """
        if not separators:
            # Hard split by character
            return [text[i:i + self.max_chars] for i in range(0, len(text), self.max_chars)]

        separator = separators[0]
        remaining_seps = separators[1:]

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        good_splits = []
        current = []
        current_len = 0

        for split in splits:
            split_len = len(split)
            if current_len + split_len + len(separator) > self.max_chars:
                if current:
                    joined = separator.join(current)
                    if len(joined) > self.max_chars:
                        # Still too big — recurse with next separator
                        good_splits.extend(self._recursive_split(joined, remaining_seps))
                    else:
                        good_splits.append(joined)
                    current = []
                    current_len = 0
            current.append(split)
            current_len += split_len + len(separator)

        if current:
            joined = separator.join(current)
            if len(joined) > self.max_chars:
                good_splits.extend(self._recursive_split(joined, remaining_seps))
            else:
                good_splits.append(joined)

        return [s for s in good_splits if s.strip()]

    def _merge_splits(self, splits: list[str]) -> list[str]:
        """
        Merge splits with overlap. Adds overlap_chars from the previous
        chunk to the start of the next for context continuity.
        """
        if not splits:
            return []

        merged = []
        prev_tail = ""

        for i, split in enumerate(splits):
            if prev_tail:
                combined = prev_tail + " " + split
            else:
                combined = split

            merged.append(combined)
            # Tail of this chunk becomes prefix of next
            prev_tail = split[-self.overlap_chars:] if len(split) > self.overlap_chars else split

        return merged

    def _detect_heading(self, page_text: str, offset: int) -> str:
        """
        Detect the nearest heading before `offset` in page_text.
        Heuristic: a line that is ALL CAPS, or ends without period,
        or matches common heading patterns.
        """
        text_before = page_text[:offset]
        lines = text_before.split("\n")

        heading_patterns = [
            r"^#{1,6}\s+(.+)$",          # Markdown headings
            r"^([A-Z][A-Z\s]{4,})$",     # ALL CAPS lines
            r"^(\d+\.?\d*\s+[A-Z].{3,40})$",  # Numbered sections like "1.2 Introduction"
            r"^(Chapter\s+\d+.{0,40})$", # Chapter headings
        ]

        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            for pattern in heading_patterns:
                m = re.match(pattern, line)
                if m:
                    return m.group(1) if m.lastindex else line
            # Short line without punctuation often signals a heading
            if len(line) < 60 and not line.endswith((".", ",", ";", ":", "?")):
                if line[0].isupper() and len(line.split()) <= 8:
                    return line

        return ""

    def _make_chunk_id(self, doc_id: str, char_offset: int, index: int) -> str:
        """Stable, deterministic chunk ID."""
        raw = f"{doc_id}:{char_offset}:{index}"
        return hashlib.sha256(raw.encode()).hexdigest()


def chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """Convenience wrapper for one-liner usage."""
    chunker = RecursiveChunker(chunk_size=chunk_size, overlap=overlap)
    return chunker.chunk_document(doc)


if __name__ == "__main__":
    import sys
    import json
    import logging
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    from ingestion.parser import PDFParser

    if len(sys.argv) < 2:
        print("Usage: python chunker.py <path_to_pdf>")
        sys.exit(1)

    parser = PDFParser()
    doc = parser.parse(sys.argv[1])

    chunker = RecursiveChunker(chunk_size=512, overlap=64)
    chunks = chunker.chunk_document(doc)

    print(f"\n{'='*50}")
    print(f"Document: {doc.doc_id}  |  Total chunks: {len(chunks)}")
    print(f"\nFirst 3 chunks:\n")
    for chunk in chunks[:3]:
        print(f"  {chunk}")
        print(f"  Heading: {chunk.section_heading or '(none)'}")
        print(f"  Text preview: {chunk.text[:150]}...")
        print()
