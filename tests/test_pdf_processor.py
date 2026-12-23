"""Automated tests for PDF extraction, validation, and edge-case handling."""

from __future__ import annotations

import pymupdf
import pytest

from backend.pdf_processor import (
    EmptyPDFError,
    EncryptedPDFError,
    PDFProcessingError,
    ScannedPDFError,
    extract_pdf,
)
from utils.helpers import validate_pdf_bytes


def _make_text_pdf(pages: list[str]) -> bytes:
    """Create an in-memory multi-page PDF with selectable text."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _make_encrypted_pdf(text: str, user_pw: str = "secret123") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=user_pw,
        owner_pw="owner999",
    )
    doc.close()
    return data


def _make_scanned_pdf() -> bytes:
    """Create an image-only PDF with zero selectable text."""
    doc = pymupdf.open()
    page = doc.new_page()
    # Create a tiny solid RGB pixmap and insert as an image covering the page
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), 0)
    pix.set_rect(pix.irect, (200, 210, 220))
    page.insert_image(pymupdf.Rect(50, 50, 450, 450), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_multipage_preserves_page_numbers() -> None:
    pdf_bytes = _make_text_pdf(
        [
            "Introduction to Artificial Intelligence and Machine Learning foundations.",
            "Retrieval-Augmented Generation combines dense search with large language models.",
            "Conclusion: Grounded answers with citations prevent hallucinations.",
        ]
    )
    extracted = extract_pdf(pdf_bytes, filename="ai_notes.pdf")

    assert extracted.filename == "ai_notes.pdf"
    assert extracted.page_count == 3
    assert extracted.empty_pages == 0
    assert extracted.total_words > 15
    assert [p.page_number for p in extracted.pages] == [1, 2, 3]
    assert "Introduction" in extracted.pages[0].text
    assert "Retrieval-Augmented" in extracted.pages[1].text
    assert "Conclusion" in extracted.pages[2].text


def test_extract_encrypted_pdf_requires_password() -> None:
    enc_bytes = _make_encrypted_pdf(
        "Confidential engineering design document for internal review.", user_pw="tata2026"
    )
    with pytest.raises(EncryptedPDFError):
        extract_pdf(enc_bytes, filename="locked.pdf")

    with pytest.raises(EncryptedPDFError):
        extract_pdf(enc_bytes, filename="locked.pdf", password="wrong")

    unlocked = extract_pdf(enc_bytes, filename="locked.pdf", password="tata2026")
    assert unlocked.page_count == 1
    assert "Confidential" in unlocked.pages[0].text


def test_extract_empty_pdf_raises_error() -> None:
    blank_bytes = _make_text_pdf(["", "   "])
    with pytest.raises(EmptyPDFError):
        extract_pdf(blank_bytes, filename="blank.pdf")


def test_extract_scanned_pdf_raises_scanned_error() -> None:
    scanned_bytes = _make_scanned_pdf()
    with pytest.raises(ScannedPDFError):
        extract_pdf(scanned_bytes, filename="scan.pdf")


def test_extract_corrupted_pdf_raises_error() -> None:
    with pytest.raises(PDFProcessingError):
        extract_pdf(b"not a pdf at all", filename="broken.pdf")


def test_validate_pdf_bytes_checks_type_size_and_magic() -> None:
    valid_pdf = _make_text_pdf(["Hello valid document with enough text."])
    ok, msg = validate_pdf_bytes("sample.pdf", valid_pdf, max_size_mb=5)
    assert ok is True
    assert msg == ""

    ok, msg = validate_pdf_bytes("notes.txt", valid_pdf, max_size_mb=5)
    assert ok is False
    assert "Invalid file type" in msg

    ok, msg = validate_pdf_bytes("empty.pdf", b"", max_size_mb=5)
    assert ok is False
    assert "empty" in msg.lower()

    ok, msg = validate_pdf_bytes("fake.pdf", b"PLAIN TEXT FAKE PDF", max_size_mb=5)
    assert ok is False
    assert "header" in msg.lower()
