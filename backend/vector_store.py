"""Per-document isolated FAISS vector store with disk persistence."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import faiss
import numpy as np

from backend.text_chunker import TextChunk
from utils.helpers import INDICES_DIR


class VectorStoreError(Exception):
    """Raised when FAISS index creation, loading, or querying fails."""


@dataclass
class SearchResult:
    """Single retrieved chunk paired with its cosine similarity score."""

    chunk: TextChunk
    score: float

    def to_citation_dict(self) -> dict:
        """Convert to a compact dictionary suitable for UI rendering and JSON history."""
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "doc_name": self.chunk.doc_name,
            "page_number": self.chunk.page_number,
            "section_heading": self.chunk.section_heading,
            "score": round(float(self.score), 4),
            "text": self.chunk.text,
        }


class DocumentVectorStore:
    """Manages strictly isolated per-document FAISS IndexFlatIP indices.

    Design rationale:
    - Each uploaded document owns its own directory: `<indices_dir>/<doc_id>/`
      containing `index.faiss`, `chunks.json`, and `embeddings.npy`.
    - Document deletion is atomic and leaves zero orphaned vectors in other docs.
    - Querying accepts explicit `doc_ids`, preventing unrelated documents from ever
      mixing during RAG retrieval, summarization, search, or quiz generation.
    """

    def __init__(self, indices_dir: Path = INDICES_DIR) -> None:
        self.indices_dir = Path(indices_dir)
        self.indices_dir.mkdir(parents=True, exist_ok=True)
        self._index_cache: Dict[str, faiss.Index] = {}
        self._chunks_cache: Dict[str, List[TextChunk]] = {}
        self._vectors_cache: Dict[str, np.ndarray] = {}

    def _doc_dir(self, doc_id: str) -> Path:
        return self.indices_dir / doc_id

    def add_document(
        self,
        doc_id: str,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Build, cache, and persist an isolated FAISS index for a document."""
        if not chunks:
            raise VectorStoreError("Cannot index a document with zero chunks.")

        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(chunks):
            raise VectorStoreError(
                f"Embedding count mismatch: got shape {arr.shape} for {len(chunks)} chunks."
            )

        # Ensure unit L2 normalization so IndexFlatIP yields exact cosine similarity
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = np.ascontiguousarray(arr / norms, dtype=np.float32)

        dim = int(arr.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(arr)

        doc_dir = self._doc_dir(doc_id)
        doc_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(index, str(doc_dir / "index.faiss"))
        np.save(str(doc_dir / "embeddings.npy"), arr)

        chunk_list = list(chunks)
        with (doc_dir / "chunks.json").open("w", encoding="utf-8") as fh:
            json.dump([c.to_dict() for c in chunk_list], fh, ensure_ascii=False, indent=2)

        self._index_cache[doc_id] = index
        self._chunks_cache[doc_id] = chunk_list
        self._vectors_cache[doc_id] = arr
        return index.ntotal

    def has_document(self, doc_id: str) -> bool:
        """Return True if an index exists in memory or on disk for doc_id."""
        if doc_id in self._index_cache:
            return True
        doc_dir = self._doc_dir(doc_id)
        return (doc_dir / "index.faiss").exists() and (doc_dir / "chunks.json").exists()

    def _load_document(self, doc_id: str) -> tuple[faiss.Index, List[TextChunk]]:
        if doc_id in self._index_cache and doc_id in self._chunks_cache:
            return self._index_cache[doc_id], self._chunks_cache[doc_id]

        doc_dir = self._doc_dir(doc_id)
        index_path = doc_dir / "index.faiss"
        chunks_path = doc_dir / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            raise VectorStoreError(f"Vector index not found for document '{doc_id}'.")

        try:
            index = faiss.read_index(str(index_path))
            with chunks_path.open("r", encoding="utf-8") as fh:
                raw_chunks = json.load(fh)
            chunks = [TextChunk.from_dict(item) for item in raw_chunks]
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to load vector index for document '{doc_id}': {exc}"
            ) from exc

        self._index_cache[doc_id] = index
        self._chunks_cache[doc_id] = chunks
        return index, chunks

    def get_chunks(self, doc_id: str) -> List[TextChunk]:
        """Return all stored chunks for a given document in page/chunk order."""
        _, chunks = self._load_document(doc_id)
        return list(chunks)

    def get_embeddings(self, doc_id: str) -> np.ndarray:
        """Return the stored float32 normalized embedding matrix for a document."""
        if doc_id in self._vectors_cache:
            return self._vectors_cache[doc_id]

        vectors_path = self._doc_dir(doc_id) / "embeddings.npy"
        if not vectors_path.exists():
            raise VectorStoreError(f"Embeddings matrix not found for document '{doc_id}'.")
        arr = np.load(str(vectors_path)).astype(np.float32)
        self._vectors_cache[doc_id] = arr
        return arr

    def get_embedding_dimension(self, doc_id: Optional[str] = None) -> Optional[int]:
        """Return the vector dimension of a document index (or the first available index)."""
        target = doc_id
        if target is None:
            if self._index_cache:
                target = next(iter(self._index_cache))
            else:
                for p in self.indices_dir.iterdir():
                    if p.is_dir() and (p / "index.faiss").exists():
                        target = p.name
                        break
        if target is None or not self.has_document(target):
            return None
        index, _ = self._load_document(target)
        return int(index.d)

    def search(
        self,
        query_embedding: np.ndarray,
        doc_ids: Sequence[str],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> List[SearchResult]:
        """Search across strictly specified document IDs and return top-K results by cosine score."""
        if not doc_ids or top_k <= 0:
            return []

        q = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
        q_norm = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(q_norm == 0, 1.0, q_norm)

        results: List[SearchResult] = []
        for doc_id in dict.fromkeys(doc_ids):  # preserve order, deduplicate
            if not self.has_document(doc_id):
                continue
            index, chunks = self._load_document(doc_id)
            if index.d != q.shape[1]:
                raise VectorStoreError(
                    f"Embedding dimension mismatch for document '{doc_id}': "
                    f"index expects {index.d}, query has {q.shape[1]}. "
                    "Re-index the document with the active embedding model."
                )

            k = min(top_k, index.ntotal)
            if k <= 0:
                continue

            scores, indices = index.search(q, k)
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(chunks):
                    continue
                fscore = float(np.clip(score, -1.0, 1.0))
                if fscore >= min_score:
                    results.append(SearchResult(chunk=chunks[idx], score=fscore))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def remove_document(self, doc_id: str) -> None:
        """Delete a document's FAISS index, embeddings, and chunk metadata completely."""
        self._index_cache.pop(doc_id, None)
        self._chunks_cache.pop(doc_id, None)
        self._vectors_cache.pop(doc_id, None)

        doc_dir = self._doc_dir(doc_id)
        if doc_dir.exists():
            shutil.rmtree(doc_dir, ignore_errors=False)
