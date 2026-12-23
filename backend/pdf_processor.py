"""PDF text extraction and structural diagnostics powered by PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pymupdf  # PyMuPDF

from utils.helpers import clean_text


class PDFProcessingError(Exception):
    """Base exception for PDF extraction failures."""


class EncryptedPDFError(PDFProcessingError):
    """Raised when a PDF is password-protected and cannot be opened."""


class EmptyPDFError(PDFProcessingError):
    """Raised when a PDF has zero pages or no readable content."""


class ScannedPDFError(PDFProcessingError):
    """Raised when a PDF appears to be scanned/image-only without extractable text."""


@dataclass
class PageContent:
    """Extracted content and statistics for a single PDF page (1-indexed)."""

    page_number: int
    text: str
    char_count: int
    word_count: int
    image_count: int
    has_text: bool


@dataclass
class ExtractedDocument:
    """Full extraction result for a single PDF file."""

    filename: str
    page_count: int
    pages: List[PageContent] = field(default_factory=list)
    total_chars: int = 0
    total_words: int = 0
    total_images: int = 0
    empty_pages: int = 0
    is_scanned_likely: bool = False
    warnings: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Concatenated text across all non-empty pages with page markers."""
        return "\n\n".join(
            f"[Page {p.page_number}]\n{p.text}" for p in self.pages if p.has_text
        )


def _open_fitz_document(
    source: bytes | str | Path,
    filename: str,
    password: Optional[str] = None,
) -> pymupdf.Document:
    """Open a PDF from bytes or path and handle encryption cleanly."""
    try:
        if isinstance(source, (str, Path)):
            doc = pymupdf.open(str(source))
        else:
            doc = pymupdf.open(stream=source, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError(
            f"Could not open '{filename}'. The file may be corrupted or not a valid PDF. Details: {exc}"
        ) from exc

    if doc.needs_pass:
        if password:
            authenticated = doc.authenticate(password)
            if authenticated == 0:
                doc.close()
                raise EncryptedPDFError(
                    f"Incorrect password for encrypted PDF '{filename}'."
                )
        else:
            doc.close()
            raise EncryptedPDFError(
                f"'{filename}' is password-protected. Please provide the PDF password to unlock it."
            )

    return doc


def extract_pdf(
    source: bytes | str | Path,
    filename: str = "document.pdf",
    password: Optional[str] = None,
) -> ExtractedDocument:
    """Extract text page-by-page from a PDF while preserving exact 1-based page numbers.

    Detects and handles:
    - Corrupted/unreadable PDFs
    - Encrypted/password-protected PDFs
    - Empty (0-page or blank-text) PDFs
    - Scanned / image-only PDFs (no embedded text layer)
    """
    doc = _open_fitz_document(source, filename=filename, password=password)

    try:
        page_count = doc.page_count
        if page_count == 0:
            raise EmptyPDFError(f"'{filename}' contains 0 pages.")

        raw_meta = doc.metadata or {}
        clean_meta = {
            "title": (raw_meta.get("title") or "").strip(),
            "author": (raw_meta.get("author") or "").strip(),
            "subject": (raw_meta.get("subject") or "").strip(),
            "creator": (raw_meta.get("creator") or "").strip(),
            "producer": (raw_meta.get("producer") or "").strip(),
        }

        pages: List[PageContent] = []
        total_chars = 0
        total_words = 0
        total_images = 0
        empty_pages = 0

        for idx in range(page_count):
            page = doc.load_page(idx)
            raw_text = page.get_text("text", sort=True) or ""
            normalized = clean_text(raw_text)
            images = page.get_images(full=False)
            image_count = len(images)

            word_count = len(normalized.split()) if normalized else 0
            char_count = len(normalized)
            has_text = char_count >= 15  # Ignore trivial stray punctuation/page stamps

            if not has_text:
                empty_pages += 1

            total_chars += char_count
            total_words += word_count
            total_images += image_count

            pages.append(
                PageContent(
                    page_number=idx + 1,
                    text=normalized,
                    char_count=char_count,
                    word_count=word_count,
                    image_count=image_count,
                    has_text=has_text,
                )
            )

        warnings: List[str] = []
        avg_chars_per_page = total_chars / max(page_count, 1)
        is_scanned_likely = avg_chars_per_page < 40 and total_images > 0

        if total_chars == 0:
            if total_images > 0:
                raise ScannedPDFError(
                    f"'{filename}' appears to be a scanned/image-only PDF ({page_count} page(s), "
                    f"{total_images} image(s), 0 selectable characters). "
                    "No OCR text layer was found. Please upload a searchable PDF or run OCR first."
                )
            raise EmptyPDFError(
                f"'{filename}' contains {page_count} page(s) but no extractable text."
            )

        if is_scanned_likely:
            warnings.append(
                "Low text density with embedded images detected. This PDF may be partially scanned; "
                "answers will only reflect embedded selectable text."
            )
        elif empty_pages > 0:
            warnings.append(
                f"{empty_pages} of {page_count} page(s) contained little or no extractable text and were skipped."
            )

        return ExtractedDocument(
            filename=filename,
            page_count=page_count,
            pages=pages,
            total_chars=total_chars,
            total_words=total_words,
            total_images=total_images,
            empty_pages=empty_pages,
            is_scanned_likely=is_scanned_likely,
            warnings=warnings,
            metadata=clean_meta,
        )
    finally:
        doc.close()
