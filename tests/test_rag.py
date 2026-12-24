"""Automated tests for FAISS isolation, RAG pipeline, JSON parsing, quiz validation & comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.document_comparator import DocumentComparator
from backend.llm_client import GeminiClient, MissingAPIKeyError, extract_json_payload
from backend.quiz_generator import QuizGenerator
from backend.rag_pipeline import RAGPipeline
from backend.text_chunker import TextChunk
from backend.vector_store import DocumentVectorStore


class _DeterministicEmbedder:
    """Tiny deterministic embedding stub for unit-testing vector retrieval without network I/O."""

    model_name = "stub-4d"

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        t = text.lower()
        vec = np.array(
            [
                1.0 + t.count("rag") + t.count("vector") + t.count("faiss"),
                1.0 + t.count("finance") + t.count("revenue") + t.count("profit"),
                1.0 + t.count("quiz") + t.count("exam") + t.count("student"),
                0.5 + (len(t) % 5) * 0.05,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)

    def embed_texts(self, texts):
        return np.vstack([self._encode(x) for x in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)


class _StubLLM:
    """Minimal LLM stub verifying prompts and returning controlled answers."""

    def __init__(self, reply: str = "FAISS enables fast vector search [Source: ai.pdf, Page 1]."):
        self.model = "stub-gemini"
        self.is_configured = True
        self.reply = reply
        self.last_prompt = ""

    def generate_text(self, prompt: str, **kwargs) -> str:
        self.last_prompt = prompt
        return self.reply

    def generate_json(self, prompt: str, **kwargs):
        return {
            "questions": [
                {
                    "question": "Which library powers fast vector search?",
                    "options": ["FAISS", "Matplotlib", "Flask", "Pillow"],
                    "correct_index": 0,
                    "explanation": "The document states FAISS handles vector indexing.",
                    "page_reference": "Page 1",
                }
            ]
        }


def _seed_store(tmp_path: Path):
    store = DocumentVectorStore(indices_dir=tmp_path / "indices")
    embedder = _DeterministicEmbedder()

    chunks_ai = [
        TextChunk("ai_1", "doc_ai", "ai.pdf", 1, 0, "FAISS vector search powers RAG pipelines.", 41, 6, "RAG"),
        TextChunk("ai_2", "doc_ai", "ai.pdf", 2, 1, "Chunking and embeddings preserve page numbers.", 45, 6),
    ]
    chunks_fin = [
        TextChunk("fin_1", "doc_fin", "finance.pdf", 1, 0, "Quarterly finance revenue and profit grew sharply.", 49, 7, "Q4"),
    ]
    store.add_document("doc_ai", chunks_ai, embedder.embed_texts([c.text for c in chunks_ai]))
    store.add_document("doc_fin", chunks_fin, embedder.embed_texts([c.text for c in chunks_fin]))
    return store, embedder


def test_vector_store_isolation_persistence_and_removal(tmp_path: Path) -> None:
    store, embedder = _seed_store(tmp_path)

    # Searching strictly inside doc_ai must never return doc_fin
    res_ai = store.search(embedder.embed_query("finance revenue profit"), doc_ids=["doc_ai"], top_k=5)
    assert res_ai
    assert all(r.chunk.doc_id == "doc_ai" for r in res_ai)

    # Reload from disk in a fresh store instance
    reloaded = DocumentVectorStore(indices_dir=tmp_path / "indices")
    assert reloaded.has_document("doc_ai")
    assert reloaded.get_embedding_dimension("doc_ai") == 4

    # Deleting doc_ai leaves doc_fin completely intact
    reloaded.remove_document("doc_ai")
    assert not reloaded.has_document("doc_ai")
    assert reloaded.has_document("doc_fin")


def test_rag_pipeline_citations_and_not_found_handling(tmp_path: Path) -> None:
    store, embedder = _seed_store(tmp_path)
    llm = _StubLLM()
    pipeline = RAGPipeline(embedder, store, llm)

    resp = pipeline.answer_question("How does RAG vector search work?", doc_ids=["doc_ai"], top_k=2, min_score=0.0)
    assert resp.grounded is True
    assert resp.retrieved_count == 2
    assert resp.sources[0]["doc_name"] == "ai.pdf"
    assert "ai.pdf" in llm.last_prompt
    assert "Page: 1" in llm.last_prompt

    # High similarity threshold forces honest refusal without calling LLM
    refusal = pipeline.answer_question("Unrelated quantum query", doc_ids=["doc_ai"], min_score=0.9999)
    assert refusal.grounded is False
    assert refusal.retrieved_count == 0
    assert "could not find" in refusal.answer.lower()


def test_missing_api_key_raises_clear_error() -> None:
    client = GeminiClient(api_key="", model="gemini-3.5-flash-lite")
    assert client.is_configured is False
    with pytest.raises(MissingAPIKeyError):
        client.generate_text("Hello")


def test_extract_json_payload_handles_fences() -> None:
    raw = 'Here is your output:\n```json\n{"questions": [{"id": 1}]}\n```'
    parsed = extract_json_payload(raw)
    assert isinstance(parsed, dict)
    assert parsed["questions"][0]["id"] == 1

    # Array wrapped in prose must parse as list, not first inner object
    arr = extract_json_payload('Here are results: [{"id": 1}, {"id": 2}] done.')
    assert isinstance(arr, list)
    assert len(arr) == 2


def test_placeholder_api_key_rejected() -> None:
    assert GeminiClient("your_gemini_api_key_here").is_configured is False
    assert GeminiClient("REPLACE_ME").is_configured is False


def test_quiz_generator_and_comparator_metrics(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    llm = _StubLLM()

    quiz = QuizGenerator(store, llm).generate_quiz("doc_ai", "ai.pdf", num_questions=3, difficulty="Easy")
    assert len(quiz) == 1
    assert quiz[0].correct_index == 0
    assert len(quiz[0].options) == 4

    report = DocumentComparator(store, llm).compare(
        "doc_ai", "ai.pdf", "doc_fin", "finance.pdf", include_llm_analysis=False
    )
    assert 0.0 <= report.metrics.overall_similarity <= 1.0
    assert len(report.metrics.top_matching_pairs) >= 1


def test_quiz_rejects_bool_and_duplicate_options(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)

    class _BadQuizLLM:
        model = "stub"
        is_configured = True

        def generate_json(self, prompt: str, **kwargs):
            return {
                "questions": [
                    {"question": "Bool idx?", "options": ["A", "B", "C", "D"], "correct_index": True},
                    {"question": "Dup opts?", "options": ["Same", "same", "C", "D"], "correct_index": 0},
                    {
                        "question": "Valid?",
                        "options": ["FAISS", "CSV", "PNG", "SVG"],
                        "correct_index": 0,
                        "explanation": "Grounded.",
                        "page_reference": "Page 1",
                    },
                ]
            }

    qs = QuizGenerator(store, _BadQuizLLM()).generate_quiz("doc_ai", "ai.pdf", num_questions=5)
    assert len(qs) == 1
    assert qs[0].question == "Valid?"


def test_comparator_raises_clean_error_on_dimension_mismatch(tmp_path: Path) -> None:
    from backend.vector_store import VectorStoreError

    store, _ = _seed_store(tmp_path)
    store.add_document(
        "doc_8d",
        [TextChunk("d8_1", "doc_8d", "other.pdf", 1, 0, "Different model embedding dimension.", 36, 5)],
        np.ones((1, 8), dtype=np.float32),
    )
    with pytest.raises(VectorStoreError, match="mismatched embedding dimensions"):
        DocumentComparator(store, _StubLLM()).compare(
            "doc_ai", "ai.pdf", "doc_8d", "other.pdf", include_llm_analysis=False
        )


def test_gemini_friendly_error_messages() -> None:
    msg_401 = GeminiClient._friendly_error_message(Exception("401 API key not valid"))
    assert "Invalid Gemini API key" in msg_401

    msg_429 = GeminiClient._friendly_error_message(Exception("429 quota exceeded"))
    assert "quota" in msg_429.lower()

    msg_404 = GeminiClient._friendly_error_message(Exception("404 model not found"))
    assert "not found" in msg_404.lower()

    msg_403 = GeminiClient._friendly_error_message(Exception("403 permission denied"))
    assert "permission" in msg_403.lower()


def test_get_config_supports_streamlit_secrets_and_similarity_rounding(monkeypatch) -> None:
    from utils import helpers

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(helpers, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(helpers, "dotenv_values", lambda path: {})
    monkeypatch.setattr(helpers, "_read_streamlit_secret", lambda name: "secret_from_cloud" if name == "GEMINI_API_KEY" else "")

    cfg = helpers.get_config()
    assert cfg.gemini_api_key == "secret_from_cloud"

    assert helpers.similarity_label(0.4163) == ("Strong Match", "info")
    assert helpers.similarity_label(0.649) == ("High Match", "success")


def test_document_manager_rejects_invalid_and_empty_uploads(tmp_path: Path) -> None:
    from backend.document_manager import DocumentManager, DocumentManagerError

    store = DocumentVectorStore(tmp_path / "indices")
    mgr = DocumentManager(
        _DeterministicEmbedder(),
        store,
        uploads_dir=tmp_path / "uploads",
        metadata_file=tmp_path / "meta.json",
        max_file_size_mb=1,
    )
    with pytest.raises(DocumentManagerError, match="Invalid file type"):
        mgr.ingest_pdf("notes.txt", b"hello")
    with pytest.raises(DocumentManagerError, match="empty"):
        mgr.ingest_pdf("empty.pdf", b"")
    with pytest.raises(DocumentManagerError, match="header"):
        mgr.ingest_pdf("fake.pdf", b"not a real pdf header")
    with pytest.raises(DocumentManagerError, match="limit"):
        mgr.ingest_pdf("huge.pdf", b"%PDF-" + b"x" * (2 * 1024 * 1024))


def test_summarizer_all_modes_and_mapreduce(tmp_path: Path) -> None:
    from backend.summarizer import SUMMARY_MODES, DocumentSummarizer

    store = DocumentVectorStore(tmp_path / "indices")
    embedder = _DeterministicEmbedder()
    big_chunks = [
        TextChunk(f"c{i}", "big_doc", "big.pdf", i + 1, i, "RAG pipeline architecture details. " * 70, 2450, 280)
        for i in range(10)
    ]
    store.add_document("big_doc", big_chunks, embedder.embed_texts([c.text for c in big_chunks]))
    llm = _StubLLM(reply="Summary text [Page 1].")
    summarizer = DocumentSummarizer(store, llm)

    for mode in SUMMARY_MODES:
        out = summarizer.summarize("big_doc", "big.pdf", mode=mode)
        assert "Summary text" in out

    with pytest.raises(ValueError, match="Unsupported summary mode"):
        summarizer.summarize("big_doc", "big.pdf", mode="unknown")
