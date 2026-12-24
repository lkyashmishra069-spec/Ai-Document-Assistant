# DocuMind AI — Intelligent AI-Powered Document Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-0F172A?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-1D4ED8?style=flat-square&logo=streamlit)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0284C7?style=flat-square)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-2563EB?style=flat-square)
![License](https://img.shields.io/badge/Status-Portfolio%20Ready-059669?style=flat-square)

**DocuMind AI** is a production-quality, commercial-grade **Retrieval-Augmented Generation (RAG)** application built with Python, Streamlit, PyMuPDF, LangChain text splitters, Sentence Transformers, FAISS, and Google Gemini. It lets users upload multiple PDF documents, chat with them using strictly grounded citations, run local semantic search, generate multi-level summaries, take auto-graded MCQ quizzes, and compare documents side-by-side.

---

## Key Features

| Module | Capabilities |
| :--- | :--- |
| **Document Upload & Library** | Multi-PDF upload, type/size/magic-byte validation, SHA-256 deduplication, page-preserving PyMuPDF extraction, graceful handling for encrypted (with optional password), empty, scanned/image-only, and corrupted PDFs. |
| **AI Document Chat (RAG)** | Context-aware chatbot powered by isolated FAISS retrieval instead of stuffing entire PDFs into the prompt. Displays inline `[Source: filename, Page X]` citations, expandable source cards, similarity scores, and refuses to invent unsupported answers. |
| **Smart Summarizer** | Four modes — **Executive Summary**, **Detailed Summary**, **Section-Wise Summary**, and **Key Points, Findings & Conclusions** — with automatic map-reduce handling for large documents and Markdown download. |
| **Semantic Search** | Pure vector similarity search powered locally by Sentence Transformers + FAISS `IndexFlatIP` (works **offline without an API key**). Ranked passages display page numbers, section headings, and cosine similarity meters. |
| **AI Quiz Studio** | Generates schema-validated MCQs at **Easy**, **Medium**, and **Hard** difficulty levels with interactive form submission, instant grading, score banner, page references, and detailed explanations. |
| **Document Comparison** | Hybrid comparison combining quantitative embedding similarity metrics (centroid cosine similarity + A↔B coverage + top matching passage pairs) with a structured Gemini topic/similarity/difference report. |
| **Strict Document Isolation** | Each PDF owns its own isolated FAISS index directory (`data/indices/<doc_id>/`) and metadata entry so unrelated documents never mix and deletion is atomic. |
| **API & Engine Settings** | Transparent configuration screen showing API status, model selector, session-only key override, live connection test, and chunking parameter sliders. |

---

## Technology Stack

- **Frontend:** Streamlit with custom dark navy-blue & crisp white SaaS CSS (`frontend/styles.py`)
- **PDF Processing:** PyMuPDF (`fitz`)
- **Chunking:** `langchain-text-splitters` (`RecursiveCharacterTextSplitter`)
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`, L2-normalized dense vectors)
- **Vector Database:** FAISS (`IndexFlatIP` for exact cosine similarity)
- **LLM Integration:** Google Gemini API via the official `google-genai` SDK
- **Data & Utilities:** NumPy, Pandas, `python-dotenv`
- **Testing:** `pytest`

---

## System Architecture

```text
AI-Document-Assistant/
├── app.py                        # Streamlit SaaS frontend & page routing
├── requirements.txt              # Stable, compatible package constraints
├── .env.example                  # Environment variable template (no secrets)
├── .gitignore                    # Blocks .env, .venv, uploads & indices
├── .streamlit/config.toml        # Clean light theme & upload limits
│
├── backend/
│   ├── __init__.py
│   ├── pdf_processor.py          # PyMuPDF extraction + encrypted/empty/scanned handling
│   ├── text_chunker.py           # LangChain page-aware chunking + heading detection
│   ├── embeddings.py             # Lazy-loaded SentenceTransformer (L2-normalized)
│   ├── vector_store.py           # Isolated per-document FAISS IndexFlatIP persistence
│   ├── llm_client.py             # Centralized google-genai client & JSON parser
│   ├── rag_pipeline.py           # Retrieval, grounding prompt & citation builder
│   ├── summarizer.py             # 4-mode summarizer with map-reduce for large PDFs
│   ├── quiz_generator.py         # Difficulty-aware MCQ generation & validation
│   ├── document_comparator.py    # Vector similarity metrics + Gemini comparison report
│   └── document_manager.py       # Validation, deduplication, storage & lifecycle
│
├── frontend/
│   ├── __init__.py
│   └── styles.py                 # Commercial SaaS CSS & reusable UI components
│
├── utils/
│   ├── __init__.py
│   └── helpers.py                # Config loading, validation, formatting & export
│
├── data/
│   ├── uploads/                  # Runtime PDF storage (git-ignored)
│   └── indices/                  # Per-doc FAISS indices & metadata (git-ignored)
│
└── tests/
    ├── test_pdf_processor.py     # PDF extraction & edge-case tests
    ├── test_chunker.py           # LangChain chunking & page provenance tests
    └── test_rag.py               # FAISS isolation, RAG, quiz & comparator tests
```

---

## RAG Workflow

```text
PDF Upload ──► Magic-Byte & Size Validation ──► PyMuPDF Page-by-Page Extraction
                                                       │
                                                       ▼
Isolated FAISS IndexFlatIP ◄── L2-Normalized Embeddings ◄── LangChain Recursive Chunking
         │                      (all-MiniLM-L6-v2)          (page_number preserved)
         ▼
User Query ──► Query Embedding ──► Scoped Top-K Cosine Search ──► Threshold Filter
                                                                        │
                                ┌─── No match ──► Honest "Not found" refusal
                                │
                                └─── Matched chunks ──► Strict Grounded Gemini Prompt
                                                              │
                                                              ▼
                                            Cited Answer + Expandable Source Cards
```

---

## Installation Instructions

### 1. Clone the repository
```bash
git clone https://github.com/lkyashmishra069-spec/Ai-Document-Assistant.git
cd Ai-Document-Assistant
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Environment Configuration

1. Generate a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`:
   ```powershell
   copy .env.example .env
   ```
3. Add your API key inside `.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   ```

> **Security Note:** `.env`, `data/uploads/`, and `data/indices/` are excluded via `.gitignore` so API keys and private documents are never committed to GitHub. You can also enter a temporary session-only key inside the **API & Settings** page.

---

## Running the Application

```bash
streamlit run app.py
```

The application opens at `http://localhost:8501`.

> **Without a Gemini API key:** Local PDF indexing, FAISS storage, **Semantic Search**, and quantitative **Document Comparison** metrics still work. Live AI Chat, Summarization, Quiz Generation, and Qualitative Comparison will clearly prompt you to configure `GEMINI_API_KEY`.

---

## Running Tests & Verification

```bash
# Compile-check all Python modules
python -m compileall app.py backend frontend utils tests

# Run automated unit tests
pytest -v
```

---

## Screenshots

### Overview Dashboard
![DocuMind AI Overview Dashboard](docs/screenshots/dashboard.png)

### Semantic Vector Search (`all-MiniLM-L6-v2` + FAISS)
![DocuMind AI Semantic Search](docs/screenshots/semantic_search.png)

### Document Comparison (Quantitative Similarity & Passage Pairs)
![DocuMind AI Document Comparison](docs/screenshots/document_compare.png)

_Additional screenshots requiring a live `GEMINI_API_KEY` (AI Document Chat, Smart Summarizer, Quiz Studio) can be added under `docs/screenshots/` once your key is configured in `.env`._

---

## Future Improvements

- Optional **OCR fallback** (Tesseract / PaddleOCR) for scanned image-only PDFs.
- Support for **DOCX, PPTX, TXT, and Markdown** documents.
- **Hybrid retrieval** combining BM25 keyword scoring with dense FAISS vectors (Reciprocal Rank Fusion).
- Cross-encoder **reranking** to further boost top-K citation precision.
- Exportable PDF reports for summaries, quizzes, and comparison analyses.
- Docker containerization and cloud deployment configuration (Streamlit Community Cloud / Render).

---

## License

Built as an academic and professional AI engineering portfolio project.
