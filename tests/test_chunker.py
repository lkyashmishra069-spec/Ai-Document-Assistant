"""Automated tests for page-aware LangChain text chunking."""

from __future__ import annotations

import pytest

from backend.pdf_processor import ExtractedDocument, PageContent
from backend.text_chunker import TextChunker


def test_chunker_splits_long_pages_and_preserves_page_numbers() -> None:
    long_page_1 = "1. Introduction\n" + (
        "Retrieval-Augmented Generation improves factual accuracy in enterprise AI systems. " * 22
    )
    page_2 = "2. Conclusion\nGrounded citations enable verifiable answers across PDF archives."

    doc = ExtractedDocument(
        filename="rag_paper.pdf",
        page_count=2,
        pages=[
            PageContent(1, long_page_1, len(long_page_1), len(long_page_1.split()), 0, True),
            PageContent(2, page_2, len(page_2), len(page_2.split()), 0, True),
        ],
        total_chars=len(long_page_1) + len(page_2),
        total_words=len(long_page_1.split()) + len(page_2.split()),
    )

    chunker = TextChunker(chunk_size=400, chunk_overlap=80)
    chunks = chunker.chunk_document(doc, doc_id="doc123")

    assert len(chunks) >= 4
    page_1_chunks = [c for c in chunks if c.page_number == 1]
    page_2_chunks = [c for c in chunks if c.page_number == 2]

    assert len(page_1_chunks) >= 3
    assert len(page_2_chunks) == 1
    assert all(c.doc_id == "doc123" for c in chunks)
    assert all(c.doc_name == "rag_paper.pdf" for c in chunks)
    assert page_1_chunks[0].section_heading == "1. Introduction"
    assert page_2_chunks[0].section_heading == "2. Conclusion"

    # Unique chunk IDs & clean round-trip serialization
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].to_dict()["page_number"] == 1


def test_chunker_skips_empty_pages() -> None:
    doc = ExtractedDocument(
        filename="sparse.pdf",
        page_count=2,
        pages=[
            PageContent(1, "", 0, 0, 0, False),
            PageContent(2, "Valid content on page two with sufficient length.", 48, 8, 0, True),
        ],
    )
    chunks = TextChunker(chunk_size=300, chunk_overlap=50).chunk_document(doc, doc_id="sparse1")
    assert len(chunks) == 1
    assert chunks[0].page_number == 2


def test_chunker_validates_parameters() -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=50, chunk_overlap=10)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=300, chunk_overlap=300)
