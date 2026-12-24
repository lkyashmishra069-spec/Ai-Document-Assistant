"""Local dense embedding generation powered by Sentence Transformers."""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when the embedding model cannot be loaded or fails during encoding."""


class EmbeddingService:
    """Lazy-loading wrapper around SentenceTransformer producing L2-normalized float32 vectors.

    Using L2-normalized embeddings allows FAISS IndexFlatIP (inner product) to compute exact
    cosine similarity in [−1, 1] with high speed and numerical stability.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._dimension: Optional[int] = None

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying SentenceTransformer model is currently loaded in memory."""
        return self._model is not None

    @property
    def dimension(self) -> int:
        """Vector dimensionality of the configured embedding model."""
        if self._dimension is None:
            model = self._load_model()
            dim_fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
            self._dimension = int(dim_fn())
        return self._dimension

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading SentenceTransformer model: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
                dim_fn = (
                    getattr(self._model, "get_embedding_dimension", None)
                    or self._model.get_sentence_embedding_dimension
                )
                self._dimension = int(dim_fn())
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}'. "
                    "Ensure `sentence-transformers` is installed and internet access is available "
                    f"for the initial model download. Details: {exc}"
                ) from exc
        return self._model

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for a sequence of texts."""
        if not texts:
            dim = self._dimension or 384
            return np.empty((0, dim), dtype=np.float32)

        model = self._load_model()
        clean_texts = [t if (t and t.strip()) else " " for t in texts]

        try:
            vectors = model.encode(
                clean_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        # Guarantee unit-norm vectors for exact inner-product cosine similarity
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
        return np.ascontiguousarray(arr, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized 1D float32 embedding vector for a single query string."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        return self.embed_texts([query.strip()], batch_size=1)[0]


def cosine_similarity_matrix(vectors_a: np.ndarray, vectors_b: np.ndarray) -> np.ndarray:
    """Compute exact pairwise cosine similarity between two 2D normalized float32 arrays."""
    if vectors_a.size == 0 or vectors_b.size == 0:
        return np.empty((vectors_a.shape[0], vectors_b.shape[0]), dtype=np.float32)
    a = np.asarray(vectors_a, dtype=np.float32)
    b = np.asarray(vectors_b, dtype=np.float32)
    a = a / np.where((n := np.linalg.norm(a, axis=1, keepdims=True)) == 0, 1.0, n)
    b = b / np.where((n := np.linalg.norm(b, axis=1, keepdims=True)) == 0, 1.0, n)
    return np.clip(a @ b.T, -1.0, 1.0)
