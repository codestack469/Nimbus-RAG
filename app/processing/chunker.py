"""Structure-, table-, and sentence-aware chunker with rich document metadata."""

from __future__ import annotations

import re
from typing import Any

from app.processing.extractor import ExtractedDocument

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+.+|Section\s+\d+[:.\s].+|SOP-[A-Z0-9-]+[:.\s]?.*|\d{1,2}\.\d(?:\.\d)?\s+[A-Za-z].+)$"
)


def _word_count(text: str) -> int:
    return len(text.split())


def _is_table_block(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and all(ln.startswith("|") and ln.endswith("|") for ln in lines)


def _split_large_table(block: str, target_words: int) -> list[str]:
    """Split large Markdown tables by rows while repeating the header on every chunk."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) <= 3:
        return [block]

    header_lines = lines[:2] if "---" in lines[1] else lines[:1]
    data_rows = lines[len(header_lines) :]

    chunks: list[str] = []
    curr_rows: list[str] = []
    header_words = _word_count(" ".join(header_lines))
    curr_words = header_words

    for row in data_rows:
        rw = _word_count(row)
        if curr_rows and (curr_words + rw > target_words):
            chunks.append("\n".join(header_lines + curr_rows))
            curr_rows = []
            curr_words = header_words
        curr_rows.append(row)
        curr_words += rw

    if curr_rows:
        chunks.append("\n".join(header_lines + curr_rows))
    return chunks


def _infer_access_level(folder_path: str) -> str:
    parts = [p.strip().lower() for p in folder_path.split("/") if p.strip()]
    if "restricted" in parts:
        return "restricted"
    return "internal"


def _infer_is_archived(folder_path: str, file_name: str) -> bool:
    parts = [p.strip().lower() for p in folder_path.split("/") if p.strip()]
    return "archive" in parts or "archived" in parts


def chunk_document(
    extracted: ExtractedDocument,
    *,
    doc_id: str,
    file_name: str,
    folder_path: str,
    mime_type: str,
    source: str = "gdrive",
    modified_time: str = "",
    version: str = "",
    target_words: int = 180,
    overlap_words: int = 35,
) -> list[dict[str, Any]]:
    """Split an ExtractedDocument into overlapping chunks carrying full search metadata."""
    chunks: list[dict[str, Any]] = []
    curr_section = os_base_title(file_name)
    buf: list[tuple[str, int]] = []
    has_new = False

    access_level = _infer_access_level(folder_path)
    is_archived = _infer_is_archived(folder_path, file_name)
    top_folder = folder_path.split("/")[0] if folder_path else "root"

    def emit_chunk(text: str, page: int, section: str) -> None:
        idx = len(chunks)
        chunks.append(
            {
                "chunk_id": f"{doc_id}::c{idx:04d}",
                "doc_id": doc_id,
                "file_name": file_name,
                "source": source,
                "folder_path": folder_path or "root",
                "top_folder": top_folder,
                "mime_type": mime_type,
                "modified_time": modified_time,
                "version": version,
                "access_level": access_level,
                "is_archived": is_archived,
                "ocr_used": extracted.ocr_used,
                "chunk_index": idx,
                "page": page,
                "section": section,
                "chunk_text": text,
            }
        )

    def flush(allow_short: bool = False) -> None:
        nonlocal buf, has_new
        if not buf or not has_new:
            return
        text = "\n".join(unit for unit, _ in buf).strip()
        if allow_short or _word_count(text) >= 4:
            pages = sorted({pg for _, pg in buf})
            emit_chunk(text, pages[0], curr_section)

        tail: list[tuple[str, int]] = []
        wc = 0
        for item in reversed(buf):
            if _is_table_block(item[0]):
                break  # do not carry raw table rows as prose overlap
            wc += _word_count(item[0])
            tail.insert(0, item)
            if wc >= overlap_words:
                break
        buf = tail
        has_new = False

    for page_obj in extracted.pages:
        page_num = page_obj.page
        paragraphs = [p.strip() for p in page_obj.text.split("\n\n") if p.strip()]

        for para in paragraphs:
            if _is_table_block(para):
                flush(allow_short=True)
                buf = []
                has_new = False
                for tbl_part in _split_large_table(para, target_words=target_words):
                    prefix = f"[{curr_section}]\n" if curr_section else ""
                    emit_chunk(prefix + tbl_part, page_num, curr_section)
                continue

            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            text_acc: list[str] = []

            def process_prose(prose: str) -> None:
                nonlocal buf, has_new
                if not prose:
                    return
                for sent in SENT_SPLIT_RE.split(prose):
                    sent = sent.strip()
                    if not sent:
                        continue
                    if _word_count(sent) > target_words:
                        words = sent.split()
                        parts = [
                            " ".join(words[i : i + target_words])
                            for i in range(0, len(words), target_words)
                        ]
                    else:
                        parts = [sent]
                    for part in parts:
                        buf.append((part, page_num))
                        has_new = True
                        if _word_count(" ".join(x for x, _ in buf)) >= target_words:
                            flush()

            for ln in lines:
                if HEADING_RE.match(ln):
                    if text_acc:
                        process_prose(" ".join(text_acc))
                        text_acc = []
                    flush(allow_short=True)
                    buf = []
                    has_new = False
                    curr_section = ln.lstrip("# ").strip()[:120]
                    buf.append((ln, page_num))
                    has_new = True
                else:
                    text_acc.append(ln)

            if text_acc:
                process_prose(" ".join(text_acc))

    flush(allow_short=True)
    return chunks


def os_base_title(file_name: str) -> str:
    return file_name.rsplit(".", 1)[0].replace("_", " ")
