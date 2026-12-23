"""Document lifecycle, validation, deduplication, and session persistence manager."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from backend.embeddings import EmbeddingService
from backend.pdf_processor import ExtractedDocument, extract_pdf
from backend.text_chunker import TextChunker
from backend.vector_store import DocumentVectorStore
from utils.helpers import (
    METADATA_FILE,
    UPLOADS_DIR,
    compute_sha256,
    sanitize_filename,
    validate_pdf_bytes,
)


class DocumentManagerError(Exception):
    """Raised when document ingestion, lookup, or deletion fails."""


@dataclass
class DocumentRecord:
    """Metadata record describing an indexed document in DocuMind AI."""

    doc_id: str
    filename: str
    stored_path: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    word_count: int
    char_count: int
    image_count: int
    empty_pages: int
    embedding_model: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    uploaded_at: str
    is_scanned_likely: bool = False
    warnings: List[str] = field(default_factory=list)
    pdf_metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentRecord":
        return cls(**data)


class DocumentManager:
    """Coordinates PDF validation, extraction, chunking, embedding, FAISS storage, and cleanup."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: DocumentVectorStore,
        uploads_dir: Path = UPLOADS_DIR,
        metadata_file: Path = METADATA_FILE,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_file_size_mb: int = 25,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.uploads_dir = Path(uploads_dir)
        self.metadata_file = Path(metadata_file)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_file_size_mb = max_file_size_mb

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)

        self._records: Dict[str, DocumentRecord] = {}
        self._load_metadata()

    def _load_metadata(self) -> None:
        if not self.metadata_file.exists():
            self._records = {}
            return
        try:
            with self.metadata_file.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            records: Dict[str, DocumentRecord] = {}
            for doc_id, item in raw.items():
                rec = DocumentRecord.from_dict(item)
                # Only keep records whose FAISS index still exists
                if self.vector_store.has_document(rec.doc_id):
                    records[doc_id] = rec
            self._records = records
        except Exception:
            self._records = {}

    def _save_metadata(self) -> None:
        payload = {doc_id: rec.to_dict() for doc_id, rec in self._records.items()}
        with self.metadata_file.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

    def list_documents(self) -> List[DocumentRecord]:
        """Return all indexed documents sorted newest-first."""
        return sorted(self._records.values(), key=lambda r: r.uploaded_at, reverse=True)

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        """Look up a single document record by ID."""
        return self._records.get(doc_id)

    def find_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        """Find an already-indexed document matching the given SHA-256 hash."""
        for rec in self._records.values():
            if rec.file_hash == file_hash:
                return rec
        return None

    def ingest_pdf(
        self,
        filename: str,
        file_bytes: bytes,
        password: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        allow_duplicate: bool = False,
    ) -> tuple[DocumentRecord, bool]:
        """Validate, extract, chunk, embed, and index a PDF document.

        Returns:
            (DocumentRecord, is_new) where is_new is False if an identical file was already indexed.
        """
        def _progress(pct: float, label: str) -> None:
            if progress_callback:
                progress_callback(max(0.0, min(1.0, pct)), label)

        _progress(0.05, f"Validating '{filename}'...")
        is_valid, error_msg = validate_pdf_bytes(
            filename=filename,
            data=file_bytes,
            max_size_mb=self.max_file_size_mb,
        )
        if not is_valid:
            raise DocumentManagerError(error_msg)

        file_hash = compute_sha256(file_bytes)
        if not allow_duplicate:
            existing = self.find_by_hash(file_hash)
            if existing:
                _progress(1.0, f"'{filename}' is already indexed.")
                return existing, False

        _progress(0.18, f"Extracting text and page numbers from '{filename}'...")
        extracted: ExtractedDocument = extract_pdf(
            source=file_bytes,
            filename=filename,
            password=password,
        )

        doc_id = uuid.uuid4().hex[:12]
        safe_name = sanitize_filename(filename)

        _progress(0.40, f"Chunking {extracted.page_count} page(s) with LangChain splitter...")
        chunker = TextChunker(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        chunks = chunker.chunk_document(extracted, doc_id=doc_id)
        if not chunks:
            raise DocumentManagerError(
                f"No indexable text chunks could be produced from '{filename}'."
            )

        _progress(0.58, f"Generating embeddings for {len(chunks)} chunk(s)...")
        embeddings = self.embedding_service.embed_texts([c.text for c in chunks])

        _progress(0.82, "Building isolated FAISS vector index...")
        self.vector_store.add_document(doc_id=doc_id, chunks=chunks, embeddings=embeddings)

        stored_path = self.uploads_dir / f"{doc_id}_{safe_name}"
        stored_path.write_bytes(file_bytes)

        record = DocumentRecord(
            doc_id=doc_id,
            filename=filename,
            stored_path=str(stored_path),
            file_hash=file_hash,
            file_size_bytes=len(file_bytes),
            page_count=extracted.page_count,
            chunk_count=len(chunks),
            word_count=extracted.total_words,
            char_count=extracted.total_chars,
            image_count=extracted.total_images,
            empty_pages=extracted.empty_pages,
            embedding_model=self.embedding_service.model_name,
            embedding_dim=int(embeddings.shape[1]),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            is_scanned_likely=extracted.is_scanned_likely,
            warnings=extracted.warnings,
            pdf_metadata=extracted.metadata,
        )

        self._records[doc_id] = record
        self._save_metadata()
        _progress(1.0, f"Indexed '{filename}' ({len(chunks)} chunks across {extracted.page_count} pages).")
        return record, True

    def remove_document(self, doc_id: str) -> bool:
        """Completely delete a document's PDF file, FAISS index, and metadata record."""
        record = self._records.pop(doc_id, None)
        if record is None:
            return False

        self.vector_store.remove_document(doc_id)

        pdf_path = Path(record.stored_path)
        if pdf_path.exists():
            try:
                pdf_path.unlink()
            except OSError:
                pass

        self._save_metadata()
        return True

    def clear_all_documents(self) -> int:
        """Remove all documents from storage, FAISS indices, and metadata."""
        doc_ids = list(self._records.keys())
        for doc_id in doc_ids:
            self.remove_document(doc_id)
        return len(doc_ids)

    def get_stats(self) -> dict:
        """Compute aggregate statistics across the document library."""
        docs = self.list_documents()
        total_bytes = sum(d.file_size_bytes for d in docs)
        embedding_dim = docs[0].embedding_dim if docs else None
        return {
            "total_documents": len(docs),
            "total_pages": sum(d.page_count for d in docs),
            "total_chunks": sum(d.chunk_count for d in docs),
            "total_words": sum(d.word_count for d in docs),
            "total_bytes": total_bytes,
            "embedding_dim": embedding_dim,
        }
