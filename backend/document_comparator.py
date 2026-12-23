"""Hybrid Document Comparator combining vector similarity metrics and Gemini analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from backend.embeddings import cosine_similarity_matrix
from backend.llm_client import GeminiClient
from backend.text_chunker import TextChunk
from backend.vector_store import DocumentVectorStore, VectorStoreError

COMPARATOR_SYSTEM_INSTRUCTION = """You are DocuMind AI, a senior document analyst specializing in comparative review.
Compare two documents objectively using ONLY the provided excerpts. Highlight genuine overlaps,
contrasts, focus areas, and synthesis insights. Do not invent facts."""


@dataclass
class ComparisonMetrics:
    """Quantitative embedding-based comparison computed locally without an LLM."""

    overall_similarity: float
    avg_best_match_a_to_b: float
    avg_best_match_b_to_a: float
    top_matching_pairs: List[dict] = field(default_factory=list)


@dataclass
class ComparisonReport:
    """Complete hybrid document comparison result (metrics + qualitative LLM report)."""

    doc_a_name: str
    doc_b_name: str
    metrics: ComparisonMetrics
    markdown_report: str = ""
    llm_error: str = ""


def _sample_text_for_comparison(chunks: List[TextChunk], max_chars: int = 8500) -> str:
    if not chunks:
        return ""
    total = sum(len(c.text) for c in chunks)
    if total <= max_chars:
        return "\n\n".join(f"[Page {c.page_number}] {c.text}" for c in chunks)
    step = max(1, len(chunks) // 10)
    parts: List[str] = []
    used = 0
    for idx in range(0, len(chunks), step):
        c = chunks[idx]
        if used + len(c.text) > max_chars and parts:
            break
        parts.append(f"[Page {c.page_number}] {c.text}")
        used += len(c.text)
    return "\n\n".join(parts)


class DocumentComparator:
    """Compares two indexed documents quantitatively (FAISS/NumPy embeddings) and qualitatively (Gemini)."""

    def __init__(self, vector_store: DocumentVectorStore, llm_client: GeminiClient) -> None:
        self.vector_store = vector_store
        self.llm_client = llm_client

    def compute_metrics(self, doc_a_id: str, doc_b_id: str, top_pairs: int = 5) -> ComparisonMetrics:
        """Compute local cosine similarity metrics between two documents' embedding spaces."""
        emb_a = self.vector_store.get_embeddings(doc_a_id)
        emb_b = self.vector_store.get_embeddings(doc_b_id)
        chunks_a = self.vector_store.get_chunks(doc_a_id)
        chunks_b = self.vector_store.get_chunks(doc_b_id)

        if emb_a.ndim != 2 or emb_b.ndim != 2 or emb_a.shape[1] != emb_b.shape[1]:
            dim_a = emb_a.shape[1] if emb_a.ndim == 2 else "unknown"
            dim_b = emb_b.shape[1] if emb_b.ndim == 2 else "unknown"
            raise VectorStoreError(
                f"Cannot compare documents with mismatched embedding dimensions "
                f"({dim_a}d vs {dim_b}d). Re-index both documents with the same embedding model."
            )

        # Document centroid cosine similarity
        centroid_a = np.mean(emb_a, axis=0, keepdims=True)
        centroid_b = np.mean(emb_b, axis=0, keepdims=True)
        overall_sim = float(cosine_similarity_matrix(centroid_a, centroid_b)[0, 0])

        # Chunk-to-chunk similarity matrix
        sim_matrix = cosine_similarity_matrix(emb_a, emb_b)
        best_a_to_b = float(np.mean(np.max(sim_matrix, axis=1)))
        best_b_to_a = float(np.mean(np.max(sim_matrix, axis=0)))

        # Extract top matching passage pairs
        flat_indices = np.argsort(sim_matrix.ravel())[::-1]
        pairs: List[dict] = []
        seen_a = set()
        seen_b = set()
        for flat_idx in flat_indices:
            i, j = divmod(int(flat_idx), sim_matrix.shape[1])
            if i in seen_a and j in seen_b:
                continue
            pairs.append(
                {
                    "score": round(float(sim_matrix[i, j]), 4),
                    "page_a": chunks_a[i].page_number,
                    "excerpt_a": chunks_a[i].text[:260],
                    "page_b": chunks_b[j].page_number,
                    "excerpt_b": chunks_b[j].text[:260],
                }
            )
            seen_a.add(i)
            seen_b.add(j)
            if len(pairs) >= top_pairs:
                break

        return ComparisonMetrics(
            overall_similarity=round(max(0.0, min(1.0, overall_sim)), 4),
            avg_best_match_a_to_b=round(max(0.0, min(1.0, best_a_to_b)), 4),
            avg_best_match_b_to_a=round(max(0.0, min(1.0, best_b_to_a)), 4),
            top_matching_pairs=pairs,
        )

    def compare(
        self,
        doc_a_id: str,
        doc_a_name: str,
        doc_b_id: str,
        doc_b_name: str,
        include_llm_analysis: bool = True,
    ) -> ComparisonReport:
        """Compare two indexed documents and produce both metrics and structured summary."""
        if doc_a_id == doc_b_id:
            raise ValueError("Please select two different documents to compare.")

        metrics = self.compute_metrics(doc_a_id, doc_b_id)
        report = ComparisonReport(
            doc_a_name=doc_a_name,
            doc_b_name=doc_b_name,
            metrics=metrics,
        )

        if not include_llm_analysis:
            return report

        chunks_a = self.vector_store.get_chunks(doc_a_id)
        chunks_b = self.vector_store.get_chunks(doc_b_id)

        excerpt_a = _sample_text_for_comparison(chunks_a)
        excerpt_b = _sample_text_for_comparison(chunks_b)

        prompt = f"""Compare the following two documents thoroughly.

Quantitative Vector Similarity Context:
- Overall Document Embedding Similarity: {metrics.overall_similarity * 100:.1f}%
- Average Best-Match Coverage ({doc_a_name} -> {doc_b_name}): {metrics.avg_best_match_a_to_b * 100:.1f}%
- Average Best-Match Coverage ({doc_b_name} -> {doc_a_name}): {metrics.avg_best_match_b_to_a * 100:.1f}%

Produce a structured Markdown comparison with these EXACT headings:
### 1. Main Topics Comparison
(Include a clean Markdown comparison table comparing Purpose, Scope, Main Themes, and Tone.)

### 2. Key Similarities
(Bullet points grounded in both documents with page references.)

### 3. Key Differences & Unique Perspectives
(Clearly distinguish what only Document A covers vs. what only Document B covers, and where they diverge.)

### 4. Overall Comparison Summary
(Concise executive synthesis of how the two documents relate, complement, or contrast with each other.)

---
DOCUMENT A: {doc_a_name}
{excerpt_a}

---
DOCUMENT B: {doc_b_name}
{excerpt_b}"""

        report.markdown_report = self.llm_client.generate_text(
            prompt=prompt,
            system_instruction=COMPARATOR_SYSTEM_INSTRUCTION,
            temperature=0.2,
            max_output_tokens=2400,
        )
        return report
