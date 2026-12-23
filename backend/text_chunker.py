"""Page-aware text chunking using LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.pdf_processor import ExtractedDocument


@dataclass
class TextChunk:
    """A single indexed text chunk with full provenance metadata."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    word_count: int
    section_heading: str = ""

    def to_dict(self) -> dict:
        """Serialize chunk to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TextChunk":
        """Reconstruct a TextChunk from a serialized dictionary."""
        return cls(**data)


def _detect_heading(text: str) -> str:
    """Best-effort detection of a section heading at the start of a chunk or page."""
    if not text:
        return ""
    for line in text.splitlines()[:4]:
        candidate = line.strip()
        if not candidate or len(candidate) > 90:
            continue
        # Numbered headings like "1. Introduction" or "2.3 System Architecture"
        if re.match(r"^(\d+(\.\d+)*\.?\s+)[A-Z]", candidate):
            return candidate
        # Short title-like uppercase or title-case lines without trailing period
        if (
            3 <= len(candidate) <= 65
            and not candidate.endswith((".", ",", ";", ":"))
            and (candidate.isupper() or candidate.istitle())
            and len(candidate.split()) <= 10
        ):
            return candidate
    return ""


class TextChunker:
    """Splits extracted PDF pages into overlapping chunks while preserving page citations."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            length_function=len,
            is_separator_regex=False,
        )

    def chunk_document(self, document: ExtractedDocument, doc_id: str) -> List[TextChunk]:
        """Split every non-empty page of an ExtractedDocument into metadata-rich chunks.

        Splitting per-page guarantees that every chunk belongs to an exact, unambiguous
        page number for precise RAG citations.
        """
        chunks: List[TextChunk] = []
        chunk_index = 0
        current_heading = ""

        for page in document.pages:
            if not page.has_text or not page.text.strip():
                continue

            page_heading = _detect_heading(page.text)
            if page_heading:
                current_heading = page_heading

            splits = self._splitter.split_text(page.text)
            for part in splits:
                text = part.strip()
                if len(text) < 20:
                    continue

                detected = _detect_heading(text) or current_heading
                chunk_id = f"{doc_id}_p{page.page_number}_c{chunk_index}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        doc_name=document.filename,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=text,
                        char_count=len(text),
                        word_count=len(text.split()),
                        section_heading=detected,
                    )
                )
                chunk_index += 1

        return chunks
