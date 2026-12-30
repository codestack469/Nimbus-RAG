"""Tests for document extraction, encoding fallback, OCR, table chunking, and edge cases."""

import os
import pytest

from app.processing.chunker import chunk_document
from app.processing.extractor import ExtractionError, UnsupportedFileError, extract_document

SAMPLE_ROOT = next(
    (
        p
        for p in (
            "/Users/shresthnanwani/Downloads/nimbus_sample_data",
            "/Users/shresthnanwani/Downloads/Projects & Code/nimbus_sample_data",
        )
        if os.path.exists(p)
    ),
    "/Users/shresthnanwani/Downloads/nimbus_sample_data",
)
DRIVE_UPLOAD = os.path.join(SAMPLE_ROOT, "drive_upload")

pytestmark = pytest.mark.skipif(
    not os.path.exists(SAMPLE_ROOT),
    reason="nimbus_sample_data directory not found on disk",
)


def _read(rel_path: str) -> bytes:
    with open(os.path.join(SAMPLE_ROOT, rel_path), "rb") as f:
        return f.read()


def test_refund_policy_versions():
    v2 = extract_document(_read("drive_upload/Policies/Refund_Policy.pdf"), "Refund_Policy.pdf", "application/pdf")
    v3 = extract_document(_read("sync_changes/Refund_Policy.pdf"), "Refund_Policy.pdf", "application/pdf")
    assert "14 days" in v2.pages[0].text
    assert "10 days" in v3.pages[0].text


def test_travel_expense_multipage_table_keeps_headers():
    doc = extract_document(
        _read("drive_upload/Policies/Travel_Expense_Policy.pdf"),
        "Travel_Expense_Policy.pdf",
        "application/pdf",
    )
    chunks = chunk_document(
        doc,
        doc_id="travel-1",
        file_name="Travel_Expense_Policy.pdf",
        folder_path="Policies",
        mime_type="application/pdf",
        target_words=180,
    )
    g7_chunks = [c for c in chunks if "G7, Tier 2" in c["chunk_text"]]
    assert len(g7_chunks) == 1
    assert "Hotel (INR)" in g7_chunks[0]["chunk_text"]
    assert "6400" in g7_chunks[0]["chunk_text"]


def test_docx_tables_and_compliance():
    leave = extract_document(
        _read("drive_upload/HR/Leave_Policy.docx"),
        "Leave_Policy.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert "| Intern | 6 | 4 | 4 |" in leave.pages[0].text

    comp = extract_document(
        _read("drive_upload/Policies/Compliance_Policy.docx"),
        "Compliance_Policy.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert "INR 2,000" in comp.pages[0].text
    assert "8 years" in comp.pages[0].text


def test_employee_handbook_needle_isolated():
    hb = extract_document(
        _read("drive_upload/HR/Employee_Handbook.pdf"),
        "Employee_Handbook.pdf",
        "application/pdf",
    )
    chunks = chunk_document(
        hb,
        doc_id="hb-1",
        file_name="Employee_Handbook.pdf",
        folder_path="HR",
        mime_type="application/pdf",
        target_words=180,
    )
    budget_chunks = [c for c in chunks if "25,000" in c["chunk_text"]]
    assert len(budget_chunks) == 1
    assert "Section 31" in budget_chunks[0]["section"]


def test_latin1_txt_decoding():
    doc = extract_document(
        _read("drive_upload/Edge_Cases/Cafeteria_Notice_latin1.txt"),
        "Cafeteria_Notice_latin1.txt",
        "text/plain",
    )
    txt = doc.pages[0].text
    assert "Café Nimbus" in txt
    assert "crème brûlée" in txt
    assert "£2" in txt


def test_scanned_pdf_ocr():
    doc = extract_document(
        _read("drive_upload/Edge_Cases/Vendor_Agreement_Scanned.pdf"),
        "Vendor_Agreement_Scanned.pdf",
        "application/pdf",
        enable_ocr=True,
    )
    assert doc.ocr_used is True
    assert "Kaveri Logistics" in doc.pages[0].text
    assert "45 days from invoice date" in doc.pages[0].text


def test_edge_case_failures_are_clean_errors():
    with pytest.raises(ExtractionError, match="Password-protected"):
        extract_document(
            _read("drive_upload/Edge_Cases/Board_Minutes_Locked.pdf"),
            "Board_Minutes_Locked.pdf",
            "application/pdf",
        )

    with pytest.raises(ExtractionError, match="Corrupt"):
        extract_document(
            _read("drive_upload/Edge_Cases/Corrupt_Report.pdf"),
            "Corrupt_Report.pdf",
            "application/pdf",
        )

    with pytest.raises(ExtractionError, match="Empty"):
        extract_document(
            _read("drive_upload/Edge_Cases/Empty_Notes.txt"),
            "Empty_Notes.txt",
            "text/plain",
        )

    with pytest.raises(UnsupportedFileError):
        extract_document(
            _read("drive_upload/Edge_Cases/Office_Photo.png"),
            "Office_Photo.png",
            "image/png",
        )


def test_short_pdf_and_docx_extract_cleanly():
    import io

    import docx
    import fitz

    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "Luffy wins")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    extracted_pdf = extract_document(pdf_bytes, "tiny.pdf", "application/pdf", enable_ocr=False)
    assert "Luffy wins" in extracted_pdf.pages[0].text

    word_doc = docx.Document()
    word_doc.add_paragraph("Hi")
    buf = io.BytesIO()
    word_doc.save(buf)

    extracted_docx = extract_document(
        buf.getvalue(),
        "tiny.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert extracted_docx.pages[0].text == "Hi"
