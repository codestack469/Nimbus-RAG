"""Extract clean text and tables from PDF, DOCX, and TXT/MD/CSV files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import docx
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
import pymupdf

from app.processing.cleaner import clean_text


class ExtractionError(RuntimeError):
    """Raised when a supported file is corrupt, encrypted, empty, or unreadable."""


class UnsupportedFileError(ExtractionError):
    """Raised when a file's MIME type / extension is outside supported text formats."""


@dataclass(slots=True)
class ExtractedPage:
    page: int
    text: str
    ocr_used: bool = False


@dataclass(slots=True)
class ExtractedDocument:
    pages: list[ExtractedPage]
    ocr_used: bool = False


SUPPORTED_PDF_MIMES = {"application/pdf"}
SUPPORTED_DOCX_MIMES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
SUPPORTED_TEXT_MIMES = {"text/plain", "text/markdown", "text/csv", "application/csv"}

_ocr_engine: Any | None = None


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned_rows: list[list[str]] = []
    for r in rows:
        cells = [((c or "").replace("\n", " ").strip()) for c in r]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = padded[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _overlaps_any(bbox: tuple[float, float, float, float], boxes: list[tuple[float, float, float, float]]) -> bool:
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    for bx0, by0, bx1, by1 in boxes:
        if bx0 - 2 <= cx <= bx1 + 2 and by0 - 2 <= cy <= by1 + 2:
            return True
    return False


def _extract_pdf(data: bytes, enable_ocr: bool) -> ExtractedDocument:
    if not data or not data.lstrip().startswith(b"%PDF"):
        raise ExtractionError("File does not have a valid %PDF header")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ExtractionError(f"Corrupt or unreadable PDF: {exc}") from exc

    pages: list[ExtractedPage] = []
    any_ocr = False

    try:
        if doc.needs_pass:
            raise ExtractionError("Password-protected PDF cannot be read")
        if doc.page_count == 0:
            raise ExtractionError("PDF has 0 pages")

        for page_num, page in enumerate(doc, start=1):
            table_items: list[tuple[float, str]] = []
            table_boxes: list[tuple[float, float, float, float]] = []

            try:
                found = page.find_tables()
                for tbl in getattr(found, "tables", []):
                    md = _table_to_markdown(tbl.extract())
                    if md:
                        table_boxes.append(tuple(tbl.bbox))
                        table_items.append((tbl.bbox[1], md))
            except Exception:
                # Fall back to plain block text if table finder fails on unusual PDF geometry
                pass

            mid = page.rect.width / 2.0
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            non_table_blocks = [b for b in blocks if not _overlaps_any(b[:4], table_boxes)]

            # Check whether this page actually has two-column prose vs single-column blocks
            left_narrow = [b for b in non_table_blocks if b[2] < mid + 10]
            right_narrow = [b for b in non_table_blocks if b[0] > mid - 10]
            is_two_col = len(left_narrow) >= 2 and len(right_narrow) >= 2 and not table_boxes

            if is_two_col:
                non_table_blocks.sort(key=lambda b: (0 if b[0] < mid - 20 else 1, round(b[1]), b[0]))
                ordered_items = [(i, b[4].strip()) for i, b in enumerate(non_table_blocks) if b[4].strip()]
                raw_page_text = "\n".join(txt for _, txt in ordered_items)
            else:
                items: list[tuple[float, float, str]] = [
                    (b[1], b[0], b[4].strip()) for b in non_table_blocks if b[4].strip()
                ]
                for y0, md in table_items:
                    items.append((y0, 0.0, md))
                items.sort(key=lambda x: (round(x[0]), x[1]))
                raw_page_text = "\n\n".join(txt for _, _, txt in items)

            cleaned = clean_text(raw_page_text)
            page_ocr = False

            if len(cleaned) < 15 and page.get_images():
                if enable_ocr:
                    try:
                        pix = page.get_pixmap(dpi=200)
                        ocr = _get_ocr_engine()
                        res, _ = ocr(pix.tobytes("png"))
                        if res:
                            ocr_text = clean_text("\n".join(item[1] for item in res if len(item) >= 2))
                            if ocr_text:
                                cleaned = ocr_text
                                page_ocr = True
                                any_ocr = True
                    except Exception as exc:
                        raise ExtractionError(f"OCR failed on scanned PDF page {page_num}: {exc}") from exc

            if cleaned:
                pages.append(ExtractedPage(page=page_num, text=cleaned, ocr_used=page_ocr))
    finally:
        doc.close()

    total_chars = sum(len(p.text) for p in pages)
    if total_chars == 0:
        raise ExtractionError(
            "Scanned or empty PDF with no extractable text"
            + (" (OCR returned no text)" if enable_ocr else " (OCR disabled)")
        )

    return ExtractedDocument(pages=pages, ocr_used=any_ocr)


def _iter_docx_blocks(doc: DocxDocument):
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _extract_docx(data: bytes) -> ExtractedDocument:
    import io

    if not data:
        raise ExtractionError("Empty DOCX file")
    try:
        doc = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Corrupt or unreadable DOCX: {exc}") from exc

    parts: list[str] = []
    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            txt = block.text.strip()
            if txt:
                parts.append(txt)
        elif isinstance(block, Table):
            rows = [[cell.text.strip() for cell in row.cells] for row in block.rows]
            md = _table_to_markdown(rows)
            if md:
                parts.append(md)

    cleaned = clean_text("\n\n".join(parts))
    if not cleaned:
        raise ExtractionError("DOCX contains no extractable text")
    return ExtractedDocument(pages=[ExtractedPage(page=1, text=cleaned)], ocr_used=False)


def _decode_text_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_text(data: bytes) -> ExtractedDocument:
    if not data or not data.strip():
        raise ExtractionError("Empty text file")
    decoded = _decode_text_bytes(data)
    cleaned = clean_text(decoded)
    if not cleaned:
        raise ExtractionError("Text file contains no readable text")
    return ExtractedDocument(pages=[ExtractedPage(page=1, text=cleaned)], ocr_used=False)


def is_supported_file(file_name: str, mime_type: str) -> bool:
    ext = os.path.splitext(file_name.lower())[1]
    if mime_type in SUPPORTED_PDF_MIMES or ext == ".pdf":
        return True
    if mime_type in SUPPORTED_DOCX_MIMES or ext == ".docx":
        return True
    if mime_type in SUPPORTED_TEXT_MIMES or ext in {".txt", ".md", ".csv"}:
        return True
    return False


def extract_document(
    data: bytes,
    file_name: str,
    mime_type: str,
    enable_ocr: bool = True,
) -> ExtractedDocument:
    """Extract normalized pages and tables from raw file bytes."""
    ext = os.path.splitext(file_name.lower())[1]

    if mime_type in SUPPORTED_PDF_MIMES or ext == ".pdf":
        return _extract_pdf(data, enable_ocr=enable_ocr)
    if mime_type in SUPPORTED_DOCX_MIMES or ext == ".docx":
        return _extract_docx(data)
    if mime_type in SUPPORTED_TEXT_MIMES or ext in {".txt", ".md", ".csv"}:
        return _extract_text(data)

    raise UnsupportedFileError(f"Unsupported file type '{mime_type or ext}' for '{file_name}'")
