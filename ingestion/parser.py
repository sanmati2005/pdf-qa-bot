"""
parser.py — PDF parsing for all document types.

Handles: text-based, scanned (OCR), mixed, and table-heavy PDFs.
Returns a normalized list of PageContent objects with text + metadata.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class PDFType(Enum):
    TEXT = "text"          # Normal selectable text
    SCANNED = "scanned"    # Image-only, needs OCR
    MIXED = "mixed"        # Mix of text and scanned pages
    TABLE_HEAVY = "table_heavy"  # Spreadsheet-like, lots of tables


@dataclass
class TableContent:
    page_num: int
    table_index: int
    headers: list[str]
    rows: list[list[str]]
    raw_text: str          # Markdown-formatted table for embedding

    def to_markdown(self) -> str:
        if not self.headers:
            return self.raw_text
        header_row = " | ".join(self.headers)
        sep = " | ".join(["---"] * len(self.headers))
        data_rows = [" | ".join(str(c) for c in row) for row in self.rows]
        return f"| {header_row} |\n| {sep} |\n" + "\n".join(f"| {r} |" for r in data_rows)


@dataclass
class PageContent:
    page_num: int           # 1-indexed
    text: str               # Cleaned extracted text
    tables: list[TableContent] = field(default_factory=list)
    image_count: int = 0
    char_count: int = 0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.char_count = len(self.text)


@dataclass
class ParsedDocument:
    doc_id: str
    file_path: str
    pdf_type: PDFType
    pages: list[PageContent]
    total_pages: int
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


class PDFParser:
    """
    Multi-strategy PDF parser. Automatically detects PDF type
    and routes to the best extraction strategy.
    """

    # If a page has < this ratio of text chars vs expected, treat as scanned
    SCANNED_TEXT_RATIO_THRESHOLD = 0.1
    # Minimum chars per page to consider it "has text"
    MIN_CHARS_PER_PAGE = 50

    def __init__(self, ocr_enabled: bool = True, extract_tables: bool = True):
        self.ocr_enabled = ocr_enabled
        self.extract_tables = extract_tables
        self._check_dependencies()

    def _check_dependencies(self):
        """Warn early if optional dependencies are missing."""
        try:
            import fitz  # noqa: F401
        except ImportError:
            raise ImportError("PyMuPDF required: pip install pymupdf")

        try:
            import pdfplumber  # noqa: F401
        except ImportError:
            logger.warning("pdfplumber not installed — table extraction disabled. pip install pdfplumber")
            self.extract_tables = False

        if self.ocr_enabled:
            try:
                import pytesseract  # noqa: F401
            except ImportError:
                logger.warning("pytesseract not installed — OCR disabled. pip install pytesseract")
                self.ocr_enabled = False

    def parse(self, file_path: str | Path, doc_id: Optional[str] = None) -> ParsedDocument:
        """
        Main entry point. Auto-detects PDF type and extracts content.

        Args:
            file_path: Path to the PDF file
            doc_id: Optional identifier. Defaults to filename stem.

        Returns:
            ParsedDocument with all pages extracted.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        doc_id = doc_id or path.stem
        logger.info(f"Parsing PDF: {path.name}")

        pdf_type = self._detect_type(path)
        logger.info(f"Detected PDF type: {pdf_type.value}")

        if pdf_type == PDFType.SCANNED:
            pages = self._extract_scanned(path)
        elif pdf_type == PDFType.TABLE_HEAVY:
            pages = self._extract_with_tables(path)
        elif pdf_type == PDFType.MIXED:
            pages = self._extract_mixed(path)
        else:
            pages = self._extract_text(path)

        # Always attempt table extraction on top for non-scanned docs
        if self.extract_tables and pdf_type != PDFType.SCANNED:
            pages = self._attach_tables(path, pages)

        doc_metadata = self._extract_doc_metadata(path)

        return ParsedDocument(
            doc_id=doc_id,
            file_path=str(path),
            pdf_type=pdf_type,
            pages=pages,
            total_pages=len(pages),
            metadata=doc_metadata,
        )

    def _detect_type(self, path: Path) -> PDFType:
        """Heuristic detection of PDF type by sampling pages."""
        import fitz

        doc = fitz.open(str(path))
        total_pages = len(doc)
        sample_size = min(5, total_pages)

        text_pages = 0
        image_only_pages = 0
        table_signals = 0

        for i in range(sample_size):
            page = doc[i]
            text = page.get_text("text").strip()
            images = page.get_images(full=True)

            if len(text) >= self.MIN_CHARS_PER_PAGE:
                text_pages += 1
                # Heuristic: lots of short lines = table-like
                lines = [l for l in text.split("\n") if l.strip()]
                if lines and sum(1 for l in lines if len(l) < 40) / len(lines) > 0.6:
                    table_signals += 1
            elif images:
                image_only_pages += 1

        doc.close()

        scanned_ratio = image_only_pages / sample_size
        text_ratio = text_pages / sample_size

        if scanned_ratio >= 0.8:
            return PDFType.SCANNED
        elif scanned_ratio >= 0.3:
            return PDFType.MIXED
        elif table_signals / max(text_pages, 1) >= 0.5:
            return PDFType.TABLE_HEAVY
        else:
            return PDFType.TEXT

    def _extract_text(self, path: Path) -> list[PageContent]:
        """Fast text extraction using PyMuPDF for standard text PDFs."""
        import fitz

        pages = []
        doc = fitz.open(str(path))

        for i, page in enumerate(doc):
            raw_text = page.get_text("text")
            cleaned = self._clean_text(raw_text)
            images = page.get_images(full=True)

            pages.append(PageContent(
                page_num=i + 1,
                text=cleaned,
                image_count=len(images),
                metadata={"extraction_method": "pymupdf_text"},
            ))

        doc.close()
        logger.info(f"Extracted {len(pages)} pages via PyMuPDF")
        return pages

    def _extract_scanned(self, path: Path) -> list[PageContent]:
        """OCR-based extraction for scanned/image PDFs."""
        if not self.ocr_enabled:
            logger.warning("OCR disabled — scanned PDF will have empty text")
            return self._extract_text(path)

        import fitz
        import pytesseract
        from PIL import Image
        import io

        pages = []
        doc = fitz.open(str(path))

        for i, page in enumerate(doc):
            # Render page to image at 300 DPI for good OCR accuracy
            mat = fitz.Matrix(300 / 72, 300 / 72)
            pix = page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_bytes))

            text = pytesseract.image_to_string(img, config="--psm 3")
            cleaned = self._clean_text(text)

            pages.append(PageContent(
                page_num=i + 1,
                text=cleaned,
                image_count=1,
                metadata={"extraction_method": "tesseract_ocr"},
            ))
            logger.debug(f"OCR page {i+1}: {len(cleaned)} chars")

        doc.close()
        logger.info(f"OCR extracted {len(pages)} pages")
        return pages

    def _extract_mixed(self, path: Path) -> list[PageContent]:
        """Per-page routing: text extraction for text pages, OCR for image pages."""
        import fitz

        pages = []
        doc = fitz.open(str(path))

        for i, page in enumerate(doc):
            raw_text = page.get_text("text").strip()
            images = page.get_images(full=True)

            if len(raw_text) >= self.MIN_CHARS_PER_PAGE:
                cleaned = self._clean_text(raw_text)
                method = "pymupdf_text"
            elif images and self.ocr_enabled:
                # Render and OCR this page
                import pytesseract
                from PIL import Image
                import io

                mat = fitz.Matrix(300 / 72, 300 / 72)
                pix = page.get_pixmap(matrix=mat)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                cleaned = self._clean_text(pytesseract.image_to_string(img))
                method = "tesseract_ocr"
            else:
                cleaned = self._clean_text(raw_text)
                method = "pymupdf_fallback"

            pages.append(PageContent(
                page_num=i + 1,
                text=cleaned,
                image_count=len(images),
                metadata={"extraction_method": method},
            ))

        doc.close()
        return pages

    def _extract_with_tables(self, path: Path) -> list[PageContent]:
        """Use pdfplumber for table-heavy PDFs — better cell boundary detection."""
        try:
            import pdfplumber
        except ImportError:
            logger.warning("pdfplumber not available, falling back to PyMuPDF")
            return self._extract_text(path)

        pages = []
        with pdfplumber.open(str(path)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                cleaned = self._clean_text(text)

                pages.append(PageContent(
                    page_num=i + 1,
                    text=cleaned,
                    metadata={"extraction_method": "pdfplumber"},
                ))

        return pages

    def _attach_tables(self, path: Path, pages: list[PageContent]) -> list[PageContent]:
        """
        Attach structured table data to existing pages.
        Appends table markdown to page text so it gets chunked and embedded.
        """
        try:
            import pdfplumber
        except ImportError:
            return pages

        with pdfplumber.open(str(path)) as pdf:
            for page_content in pages:
                idx = page_content.page_num - 1
                if idx >= len(pdf.pages):
                    continue

                plumber_page = pdf.pages[idx]
                raw_tables = plumber_page.extract_tables()

                if not raw_tables:
                    continue

                for t_idx, raw_table in enumerate(raw_tables):
                    if not raw_table:
                        continue

                    # First row as headers if it looks like a header row
                    headers = [str(c or "").strip() for c in raw_table[0]]
                    rows = [[str(c or "").strip() for c in row] for row in raw_table[1:]]

                    table = TableContent(
                        page_num=page_content.page_num,
                        table_index=t_idx,
                        headers=headers,
                        rows=rows,
                        raw_text="\n".join(" ".join(r) for r in raw_table),
                    )
                    page_content.tables.append(table)

                    # Append table markdown to page text for embedding
                    table_md = f"\n\n[Table {t_idx + 1}]\n{table.to_markdown()}"
                    page_content.text += table_md

        return pages

    def _extract_doc_metadata(self, path: Path) -> dict:
        """Extract PDF metadata (title, author, creation date, etc.)."""
        import fitz
        doc = fitz.open(str(path))
        meta = doc.metadata or {}
        doc.close()
        return {
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
            "title": meta.get("title", ""),
            "author": meta.get("author", ""),
            "subject": meta.get("subject", ""),
            "creator": meta.get("creator", ""),
            "creation_date": meta.get("creationDate", ""),
        }

    def _clean_text(self, text: str) -> str:
        """Normalize whitespace, remove junk characters."""
        if not text:
            return ""
        import re
        # Collapse multiple blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove form feeds and other control chars (keep newlines/tabs)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        # Normalize spaces (but not newlines)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()


if __name__ == "__main__":
    import sys
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python parser.py <path_to_pdf>")
        sys.exit(1)

    parser = PDFParser(ocr_enabled=True, extract_tables=True)
    doc = parser.parse(sys.argv[1])

    print(f"\n{'='*50}")
    print(f"Document: {doc.doc_id}")
    print(f"Type:     {doc.pdf_type.value}")
    print(f"Pages:    {doc.total_pages}")
    print(f"Metadata: {json.dumps(doc.metadata, indent=2)}")
    print(f"\nSample (first 500 chars of page 1):")
    print(doc.pages[0].text[:500] if doc.pages else "(empty)")
    if doc.pages and doc.pages[0].tables:
        print(f"\nTables on page 1: {len(doc.pages[0].tables)}")
        print(doc.pages[0].tables[0].to_markdown()[:300])
