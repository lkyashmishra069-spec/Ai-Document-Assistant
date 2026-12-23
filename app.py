"""DocuMind AI — Intelligent AI-Powered Document Assistant (Streamlit SaaS App)."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Dict, List

import pandas as pd
import streamlit as st

from backend.document_comparator import DocumentComparator
from backend.document_manager import DocumentManager, DocumentManagerError, DocumentRecord
from backend.embeddings import EmbeddingError, EmbeddingService
from backend.llm_client import AVAILABLE_GEMINI_MODELS, GeminiClient, LLMError, MissingAPIKeyError
from backend.pdf_processor import EncryptedPDFError, EmptyPDFError, PDFProcessingError, ScannedPDFError
from backend.quiz_generator import DIFFICULTY_LEVELS, QuizGenerator, QuizQuestion
from backend.rag_pipeline import RAGPipeline
from backend.summarizer import SUMMARY_MODES, DocumentSummarizer
from backend.vector_store import DocumentVectorStore, VectorStoreError
from frontend.styles import (
    inject_styles,
    render_brand_header,
    render_empty_state,
    render_kpi_card,
    render_missing_key_banner,
    render_page_header,
)
from utils.helpers import (
    build_chat_export_markdown,
    format_file_size,
    get_config,
    similarity_label,
)

# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI — Intelligent Document Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

NAV_ITEMS = [
    "🏠  Overview",
    "📂  Upload & Library",
    "💬  AI Document Chat",
    "📝  Smart Summarizer",
    "🔍  Semantic Search",
    "🧠  Quiz Studio",
    "⚖️  Document Compare",
    "⚙️  API & Settings",
]


# ------------------------------------------------------------------------------
# Cached Services & Session State Initialization
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedding_service(model_name: str) -> EmbeddingService:
    """Cache the SentenceTransformer wrapper across Streamlit reruns."""
    return EmbeddingService(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> DocumentVectorStore:
    """Cache the isolated per-document FAISS vector store manager."""
    return DocumentVectorStore()


def init_session_state() -> None:
    defaults = {
        "nav_page": NAV_ITEMS[0],
        "session_api_key": "",
        "session_model": get_config().gemini_model,
        "top_k": get_config().top_k_results,
        "min_similarity": get_config().min_similarity_score,
        "chunk_size": get_config().chunk_size,
        "chunk_overlap": get_config().chunk_overlap,
        "chat_histories": {},  # scope_key -> List[dict]
        "summaries_cache": {},  # (doc_id, mode) -> str
        "quiz_state": {},  # {"doc_id", "doc_name", "difficulty", "questions", "submitted", "answers"}
        "compare_result": None,
        "search_history": [],
        "last_upload_results": [],
        "last_compare_upload_results": [],
        "quiz_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_services():
    """Instantiate live backend service objects using current config and cached resources."""
    cfg = get_config(
        override_api_key=st.session_state.get("session_api_key", ""),
        override_model=st.session_state.get("session_model", None),
    )
    emb_service = get_embedding_service(cfg.embedding_model)
    vector_store = get_vector_store()
    doc_manager = DocumentManager(
        embedding_service=emb_service,
        vector_store=vector_store,
        chunk_size=int(st.session_state.get("chunk_size", cfg.chunk_size)),
        chunk_overlap=int(st.session_state.get("chunk_overlap", cfg.chunk_overlap)),
        max_file_size_mb=cfg.max_file_size_mb,
    )
    llm_client = GeminiClient(api_key=cfg.gemini_api_key, model=cfg.gemini_model)
    rag_pipeline = RAGPipeline(emb_service, vector_store, llm_client)
    summarizer = DocumentSummarizer(vector_store, llm_client)
    quiz_gen = QuizGenerator(vector_store, llm_client)
    comparator = DocumentComparator(vector_store, llm_client)
    return cfg, doc_manager, vector_store, emb_service, llm_client, rag_pipeline, summarizer, quiz_gen, comparator


def navigate_to(page_label: str) -> None:
    st.session_state["nav_page"] = page_label
    st.rerun()


def render_source_card(src: dict, index: int) -> None:
    """Render a styled citation/passage card with exact page number & cosine score bar."""
    score = float(src.get("score", 0.0))
    label, variant = similarity_label(score)
    pct = max(0, min(100, int(round(score * 100))))
    doc_name = html.escape(str(src.get("doc_name", "Document")))
    page_num = html.escape(str(src.get("page_number", "?")))
    heading = html.escape(str(src.get("section_heading") or ""))
    heading_html = (
        f'<span style="color:#64748B; font-size:0.76rem; font-weight:500;"> • {heading}</span>'
        if heading
        else ""
    )
    body = html.escape(str(src.get("text", "")).strip())

    st.markdown(
        f"""
        <div class="dm-source-card">
            <div class="dm-source-header">
                <div class="dm-source-meta">
                    [{index}] {doc_name}
                    <span class="dm-source-page">Page {page_num}</span>
                    {heading_html}
                </div>
                <span class="dm-badge dm-badge-{variant}">{label} • {score:.2f}</span>
            </div>
            <div class="dm-score-track">
                <div class="dm-score-fill" style="width:{pct}%;"></div>
            </div>
            <div class="dm-source-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return iso_str[:16]


# ------------------------------------------------------------------------------
# Sidebar Navigation
# ------------------------------------------------------------------------------
def render_sidebar(cfg, docs: List[DocumentRecord], llm_client: GeminiClient) -> str:
    with st.sidebar:
        render_brand_header()
        st.markdown("---")

        selected = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state["nav_page"])
            if st.session_state["nav_page"] in NAV_ITEMS
            else 0,
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown("---")
        dot_cls = "dm-dot-ok" if llm_client.is_configured else "dm-dot-warn"
        api_text = f"Gemini Ready ({cfg.gemini_model})" if llm_client.is_configured else "API Key Not Set"
        total_chunks = sum(d.chunk_count for d in docs)

        st.markdown(
            f"""
            <div class="dm-sidebar-status">
                <div style="font-weight:700; color:#F8FAFC; margin-bottom:0.32rem;">System Status</div>
                <div><span class="dm-status-dot {dot_cls}"></span>{html.escape(api_text)}</div>
                <div style="color:#94A3B8; margin-top:0.28rem;">
                    📄 {len(docs)} doc(s) &nbsp;•&nbsp; 🧩 {total_chunks} chunk(s)
                </div>
                <div style="color:#94A3B8; margin-top:0.15rem; font-family:'JetBrains Mono', monospace; font-size:0.7rem;">
                    {html.escape(cfg.embedding_model)} + FAISS
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="margin-top:1.1rem; font-size:0.72rem; color:#64748B; text-align:center;">
                DocuMind AI v1.0 &bull; Portfolio Edition
            </div>
            """,
            unsafe_allow_html=True,
        )
    return selected


# ------------------------------------------------------------------------------
# Page 1: Overview Dashboard
# ------------------------------------------------------------------------------
def page_overview(cfg, doc_manager: DocumentManager, docs: List[DocumentRecord], llm_client: GeminiClient) -> None:
    st.markdown(
        """
        <div class="dm-hero">
            <div class="dm-hero-eyebrow">⚡ Enterprise RAG Architecture &bull; FAISS + Gemini</div>
            <h1>DocuMind AI — Document Intelligence Workspace</h1>
            <p>
                Upload multi-page PDFs, ask grounded questions with exact page citations, run offline
                semantic vector search, generate structured summaries, build interactive MCQ quizzes,
                and compare documents side-by-side — powered by isolated per-document FAISS indices.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not llm_client.is_configured:
        render_missing_key_banner()

    stats = doc_manager.get_stats()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Indexed Documents", str(stats["total_documents"]), format_file_size(stats["total_bytes"]) + " stored", "blue")
    with k2:
        render_kpi_card("Total Pages Parsed", f"{stats['total_pages']:,}", f"{stats['total_words']:,} words extracted", "navy")
    with k3:
        render_kpi_card("Vector Chunks", f"{stats['total_chunks']:,}", "Isolated FAISS IndexFlatIP", "sky")
    with k4:
        dim_label = f"{stats['embedding_dim']}d" if stats["embedding_dim"] else "Ready"
        render_kpi_card(
            "AI Engine",
            "Live" if llm_client.is_configured else "Setup",
            f"{cfg.gemini_model} • {dim_label}",
            "emerald" if llm_client.is_configured else "amber",
        )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    # Quick Actions
    st.markdown("#### Quick Actions")
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        if st.button("📂 Upload PDFs", width="stretch", type="primary"):
            navigate_to(NAV_ITEMS[1])
    with qa2:
        if st.button("💬 Ask AI Chat", width="stretch"):
            navigate_to(NAV_ITEMS[2])
    with qa3:
        if st.button("🔍 Semantic Search", width="stretch"):
            navigate_to(NAV_ITEMS[4])
    with qa4:
        if st.button("⚖️ Compare Docs", width="stretch"):
            navigate_to(NAV_ITEMS[6])

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Capabilities Grid
    st.markdown("#### Platform Capabilities")
    c1, c2, c3 = st.columns(3)
    features = [
        ("💬", "Grounded RAG Chat", "Retrieves only the most relevant chunks from isolated FAISS indices and cites exact filenames and page numbers."),
        ("📝", "Smart Summarization", "Executive, detailed, section-wise, and key-findings extraction with automatic map-reduce handling for large PDFs."),
        ("🔍", "Semantic Vector Search", "Search by meaning — not just keywords — using Sentence Transformers + normalized cosine similarity locally."),
        ("🧠", "AI Quiz Studio", "Auto-generate validated MCQs across Easy, Medium, and Hard levels with scoring and page-linked explanations."),
        ("⚖️", "Document Comparison", "Combines local embedding similarity metrics with Gemini topic tables, similarities, and divergence reports."),
        ("🛡️", "Strict Document Isolation", "Each PDF owns an independent vector index and metadata directory, eliminating cross-document contamination."),
    ]
    for idx, (icon, title, desc) in enumerate(features):
        with (c1, c2, c3)[idx % 3]:
            st.markdown(
                f"""
                <div class="dm-feature-card" style="margin-bottom:0.85rem;">
                    <div class="dm-feature-icon">{icon}</div>
                    <div class="dm-card-title">{title}</div>
                    <p class="dm-card-desc">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Document Library Snapshot")
    if not docs:
        render_empty_state(
            "📄",
            "No documents indexed yet",
            "Go to Upload & Library to ingest one or more PDF documents and build their isolated FAISS vector indices.",
        )
    else:
        rows = [
            {
                "Document": d.filename,
                "Pages": d.page_count,
                "Chunks": d.chunk_count,
                "Words": d.word_count,
                "Size": format_file_size(d.file_size_bytes),
                "Embedding": f"{d.embedding_model} ({d.embedding_dim}d)",
                "Uploaded (UTC)": format_timestamp(d.uploaded_at),
            }
            for d in docs
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("Architecture & RAG Pipeline Overview"):
        st.markdown(
            """
            1. **PDF Ingestion (`PyMuPDF`)** — Extracts text page-by-page with 1-based page numbers, validates PDF magic bytes, and flags encrypted, empty, or scanned image-only PDFs.
            2. **Page-Aware Chunking (`LangChain`)** — Uses `RecursiveCharacterTextSplitter` with configurable overlap so every chunk keeps an unambiguous document ID, filename, page number, and detected heading.
            3. **Local Embeddings (`Sentence Transformers`)** — Generates L2-normalized dense vectors (`all-MiniLM-L6-v2` by default) with zero external embedding API costs.
            4. **Isolated Vector Storage (`FAISS IndexFlatIP`)** — Stores a separate index per document under `data/indices/<doc_id>/` for exact cosine similarity search and clean O(1) deletion.
            5. **Grounded Synthesis (`Google Gemini`)** — Passes only top-K retrieved excerpts into a strict anti-hallucination prompt that enforces inline `[Source: filename, Page X]` citations and refuses unsupported claims.
            """
        )


# ------------------------------------------------------------------------------
# Page 2: Upload & Document Library
# ------------------------------------------------------------------------------
def page_upload(cfg, doc_manager: DocumentManager, docs: List[DocumentRecord]) -> None:
    render_page_header(
        "Upload & Document Library",
        f"Ingest multiple PDFs (max {cfg.max_file_size_mb} MB each). Each document is stored in an isolated FAISS vector index.",
    )

    col_up, col_opt = st.columns([3, 1.15])
    with col_up:
        uploaded_files = st.file_uploader(
            "Select one or more PDF files to index",
            type=["pdf"],
            accept_multiple_files=True,
            help="Text-based PDFs are extracted with PyMuPDF while preserving exact page numbers.",
        )
    with col_opt:
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        pdf_password = st.text_input(
            "PDF Password (optional)",
            type="password",
            help="Only needed if uploading password-protected PDFs.",
        )
        allow_dup = st.checkbox("Allow duplicate copies", value=False)

    if uploaded_files:
        st.info(f"**{len(uploaded_files)} file(s)** selected and ready for processing.")
        if st.button("🚀 Process & Index Selected PDFs", type="primary"):
            progress_bar = st.progress(0.0, text="Starting document pipeline...")
            status_box = st.empty()
            batch_results = []
            success_count = 0

            for file_idx, uploaded in enumerate(uploaded_files):
                file_bytes = uploaded.getvalue()
                base = file_idx / len(uploaded_files)
                span = 1.0 / len(uploaded_files)

                def _cb(pct: float, msg: str, _base=base, _span=span) -> None:
                    progress_bar.progress(min(1.0, _base + pct * _span), text=msg)

                try:
                    record, is_new = doc_manager.ingest_pdf(
                        filename=uploaded.name,
                        file_bytes=file_bytes,
                        password=pdf_password or None,
                        progress_callback=_cb,
                        allow_duplicate=allow_dup,
                    )
                    if is_new:
                        success_count += 1
                        batch_results.append(
                            (
                                "success",
                                f"Indexed **{record.filename}** — {record.page_count} page(s), "
                                f"{record.chunk_count} chunk(s), {record.word_count:,} words.",
                            )
                        )
                        for warn in record.warnings:
                            batch_results.append(("warning", f"⚠️ **{record.filename}:** {warn}"))
                    else:
                        batch_results.append(
                            (
                                "info",
                                f"**{uploaded.name}** matches an already-indexed document (`{record.filename}`). Skipped duplicate.",
                            )
                        )
                except EncryptedPDFError as exc:
                    batch_results.append(("error", f"🔒 {exc}"))
                except ScannedPDFError as exc:
                    batch_results.append(("warning", f"🖼️ {exc}"))
                except EmptyPDFError as exc:
                    batch_results.append(("warning", f"📄 {exc}"))
                except (PDFProcessingError, DocumentManagerError, EmbeddingError, VectorStoreError) as exc:
                    batch_results.append(("error", f"❌ {exc}"))
                except Exception as exc:
                    batch_results.append(("error", f"❌ Unexpected error processing '{uploaded.name}': {exc}"))

            progress_bar.progress(1.0, text="Processing complete.")
            status_box.empty()
            st.session_state["last_upload_results"] = batch_results
            if success_count > 0:
                st.toast(f"Indexed {success_count} document(s) successfully!", icon="✅")
            st.rerun()

    if st.session_state.get("last_upload_results"):
        res_hdr, res_clr = st.columns([5, 1])
        with res_hdr:
            st.caption("Last upload status:")
        with res_clr:
            if st.button("Dismiss", key="dismiss_upload_results", width="stretch"):
                st.session_state["last_upload_results"] = []
                st.rerun()
        for level, msg in st.session_state["last_upload_results"]:
            if level == "success":
                st.success(msg)
            elif level == "warning":
                st.warning(msg)
            elif level == "info":
                st.info(msg)
            else:
                st.error(msg)

    st.markdown("---")
    hdr_col, clear_col = st.columns([4, 1])
    with hdr_col:
        st.markdown(f"#### Indexed Documents ({len(docs)})")
    with clear_col:
        if docs:
            if st.button("🗑️ Clear All", width="stretch"):
                removed = doc_manager.clear_all_documents()
                st.session_state["chat_histories"] = {}
                st.session_state["summaries_cache"] = {}
                st.session_state["quiz_state"] = {}
                st.session_state["compare_result"] = None
                st.toast(f"Removed {removed} document(s).", icon="🗑️")
                st.rerun()

    if not docs:
        render_empty_state(
            "📥",
            "Your library is empty",
            "Upload one or more PDF files above. DocuMind AI will validate, extract text with page numbers, split into overlapping chunks, generate embeddings, and save isolated FAISS indices.",
        )
        return

    for doc in docs:
        c_info, c_act = st.columns([5.2, 1.0])
        with c_info:
            warn_badge = (
                ' &nbsp;<span class="dm-badge dm-badge-warning">⚠ Partial/Scanned Notice</span>'
                if doc.warnings
                else ' &nbsp;<span class="dm-badge dm-badge-success">✓ Indexed</span>'
            )
            st.markdown(
                f"""
                <div class="dm-doc-row">
                    <div class="dm-doc-name">📄 {html.escape(doc.filename)}{warn_badge}</div>
                    <div class="dm-doc-meta">
                        ID: {doc.doc_id} &nbsp;|&nbsp;
                        {doc.page_count} pages &nbsp;|&nbsp;
                        {doc.chunk_count} chunks &nbsp;|&nbsp;
                        {doc.word_count:,} words &nbsp;|&nbsp;
                        {format_file_size(doc.file_size_bytes)} &nbsp;|&nbsp;
                        {format_timestamp(doc.uploaded_at)} UTC
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if doc.warnings:
                with st.expander(f"Warnings & Metadata — {doc.filename}"):
                    for w in doc.warnings:
                        st.warning(w)
                    st.json(doc.pdf_metadata or {"note": "No embedded PDF metadata."})
        with c_act:
            st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
            if st.button("Remove", key=f"del_{doc.doc_id}", width="stretch"):
                doc_manager.remove_document(doc.doc_id)
                st.session_state["chat_histories"] = {
                    k: v for k, v in st.session_state["chat_histories"].items() if doc.doc_id not in k.split("|")
                }
                st.session_state["summaries_cache"] = {
                    k: v for k, v in st.session_state["summaries_cache"].items() if k[0] != doc.doc_id
                }
                if st.session_state.get("quiz_state", {}).get("doc_id") == doc.doc_id:
                    st.session_state["quiz_state"] = {}
                cmp_res = st.session_state.get("compare_result")
                if cmp_res and doc.filename in (cmp_res.doc_a_name, cmp_res.doc_b_name):
                    st.session_state["compare_result"] = None
                st.toast(f"Removed '{doc.filename}'.", icon="🗑️")
                st.rerun()


# ------------------------------------------------------------------------------
# Page 3: AI Document Chat (RAG)
# ------------------------------------------------------------------------------
def page_chat(cfg, docs: List[DocumentRecord], llm_client: GeminiClient, rag_pipeline: RAGPipeline) -> None:
    render_page_header(
        "AI Document Chat",
        "Ask natural language questions grounded strictly in your selected document(s) with inline page citations.",
    )

    if not docs:
        render_empty_state(
            "💬",
            "Upload a PDF to start chatting",
            "DocuMind AI retrieves relevant passages from your indexed documents via FAISS before answering.",
        )
        return

    if not llm_client.is_configured:
        render_missing_key_banner()

    doc_map: Dict[str, DocumentRecord] = {d.doc_id: d for d in docs}
    doc_labels = {d.doc_id: f"{d.filename} ({d.page_count}p)" for d in docs}

    # Document scope selector (keeps unrelated documents strictly isolated)
    s1, s2, s3 = st.columns([3.2, 1.0, 1.0])
    with s1:
        selected_ids = st.multiselect(
            "Active Document Scope (strict isolation)",
            options=list(doc_map.keys()),
            default=[docs[0].doc_id],
            format_func=lambda did: doc_labels[did],
            help="Only passages from the selected document(s) are searched and provided to the LLM.",
        )
    with s2:
        top_k = st.number_input("Top-K Passages", min_value=1, max_value=15, value=int(st.session_state["top_k"]))
        st.session_state["top_k"] = top_k
    with s3:
        min_sim = st.slider("Min Similarity", 0.0, 0.80, float(st.session_state["min_similarity"]), 0.05)
        st.session_state["min_similarity"] = min_sim

    if not selected_ids:
        st.warning("Select at least one document in the scope selector above.")
        return

    scope_key = "|".join(sorted(selected_ids))
    scope_label = ", ".join(doc_map[i].filename for i in selected_ids)
    histories = st.session_state["chat_histories"]
    messages: List[dict] = histories.setdefault(scope_key, [])

    # Utility bar
    u1, u2, u3 = st.columns([3.8, 1.0, 1.0])
    with u1:
        st.caption(f"🎯 Querying isolated scope: **{scope_label}**")
    with u2:
        if messages:
            md_export = build_chat_export_markdown(messages, scope_label)
            st.download_button(
                "⬇ Export",
                data=md_export,
                file_name="documind_chat_transcript.md",
                mime="text/markdown",
                width="stretch",
            )
    with u3:
        if messages and st.button("Clear Chat", width="stretch"):
            histories[scope_key] = []
            st.rerun()

    # Display conversation history
    if not messages:
        st.markdown(
            """
            <div class="dm-card">
                <div class="dm-card-title">Suggested Prompts</div>
                <p class="dm-card-desc">
                    Try asking: <em>"What are the main objectives of this document?"</em>,
                    <em>"List the key findings with page references."</em>, or
                    <em>"What methodology or architecture is proposed?"</em>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in messages:
        avatar = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                meta = msg.get("meta")
                if meta:
                    badge_cls = "success" if meta.get("grounded") else "warning"
                    badge_txt = "Grounded" if meta.get("grounded") else "Not Found / Low Support"
                    st.markdown(
                        f'<span class="dm-badge dm-badge-{badge_cls}">{badge_txt}</span> '
                        f'<span class="dm-badge dm-badge-muted">{meta.get("retrieved", 0)} source(s)</span> '
                        f'<span class="dm-badge dm-badge-muted">{meta.get("latency_ms", 0):.0f} ms</span>',
                        unsafe_allow_html=True,
                    )
                sources = msg.get("sources") or []
                if sources:
                    with st.expander(f"View {len(sources)} Retrieved Source Passage(s)"):
                        for idx, src in enumerate(sources, start=1):
                            render_source_card(src, idx)

    # Chat input
    prompt = st.chat_input(f"Ask a question about {len(selected_ids)} selected document(s)...")
    if prompt:
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Retrieving relevant passages & synthesizing grounded answer..."):
                try:
                    response = rag_pipeline.answer_question(
                        question=prompt,
                        doc_ids=selected_ids,
                        top_k=int(top_k),
                        min_score=float(min_sim),
                        chat_history=messages[:-1],
                    )
                    st.markdown(response.answer)
                    badge_cls = "success" if response.grounded else "warning"
                    badge_txt = "Grounded" if response.grounded else "Not Found / Low Support"
                    st.markdown(
                        f'<span class="dm-badge dm-badge-{badge_cls}">{badge_txt}</span> '
                        f'<span class="dm-badge dm-badge-muted">{response.retrieved_count} source(s)</span> '
                        f'<span class="dm-badge dm-badge-muted">{response.latency_ms:.0f} ms</span>',
                        unsafe_allow_html=True,
                    )
                    if response.sources:
                        with st.expander(f"View {len(response.sources)} Retrieved Source Passage(s)"):
                            for idx, src in enumerate(response.sources, start=1):
                                render_source_card(src, idx)

                    messages.append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "sources": response.sources,
                            "meta": {
                                "grounded": response.grounded,
                                "retrieved": response.retrieved_count,
                                "latency_ms": response.latency_ms,
                            },
                        }
                    )
                except MissingAPIKeyError as exc:
                    st.warning(str(exc))
                    messages.pop()  # Don't leave unanswered prompt
                except (LLMError, EmbeddingError, VectorStoreError) as exc:
                    st.error(str(exc))
                    messages.pop()
                except Exception as exc:
                    st.error(f"Unexpected error: {exc}")
                    messages.pop()


# ------------------------------------------------------------------------------
# Page 4: Smart Summarizer
# ------------------------------------------------------------------------------
def page_summarizer(docs: List[DocumentRecord], llm_client: GeminiClient, summarizer: DocumentSummarizer) -> None:
    render_page_header(
        "Smart Summarizer",
        "Generate executive summaries, detailed breakdowns, section-wise outlines, or structured findings & conclusions.",
    )

    if not docs:
        render_empty_state(
            "📝",
            "No documents available to summarize",
            "Upload a PDF first in Upload & Library to generate multi-level summaries.",
        )
        return

    if not llm_client.is_configured:
        render_missing_key_banner()

    doc_map = {d.doc_id: d for d in docs}
    c1, c2, c3 = st.columns([2.4, 2.0, 1.1])
    with c1:
        doc_id = st.selectbox(
            "Select Document",
            options=list(doc_map.keys()),
            format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count}p)",
        )
    with c2:
        mode = st.selectbox(
            "Summary Mode",
            options=list(SUMMARY_MODES.keys()),
            format_func=lambda m: SUMMARY_MODES[m],
        )
    with c3:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        run_btn = st.button("✨ Generate Summary", type="primary", width="stretch")

    selected_doc = doc_map[doc_id]
    cache_key = (doc_id, mode)

    if run_btn:
        with st.spinner(f"Generating {SUMMARY_MODES[mode]} for '{selected_doc.filename}'..."):
            try:
                summary_md = summarizer.summarize(doc_id=doc_id, doc_name=selected_doc.filename, mode=mode)
                st.session_state["summaries_cache"][cache_key] = summary_md
                st.toast("Summary generated!", icon="✨")
            except MissingAPIKeyError as exc:
                st.warning(str(exc))
            except (LLMError, VectorStoreError, ValueError) as exc:
                st.error(str(exc))

    summary_text = st.session_state["summaries_cache"].get(cache_key)
    if summary_text:
        st.markdown(
            f'<div class="dm-card">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">'
            f'<div class="dm-card-title">{SUMMARY_MODES[mode]} — {html.escape(selected_doc.filename)}</div>'
            f'<span class="dm-badge dm-badge-info">{selected_doc.page_count} pages • {selected_doc.chunk_count} chunks</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(summary_text)
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            "⬇ Download Summary (.md)",
            data=f"# {SUMMARY_MODES[mode]}: {selected_doc.filename}\n\n{summary_text}",
            file_name=f"{selected_doc.filename.replace('.pdf', '')}_{mode}_summary.md",
            mime="text/markdown",
        )
    else:
        render_empty_state(
            "✨",
            "Ready to summarize",
            "Choose a document and summary format above, then click Generate Summary. Large documents automatically use map-reduce compression.",
        )


# ------------------------------------------------------------------------------
# Page 5: Semantic Search (Works 100% locally without Gemini API Key!)
# ------------------------------------------------------------------------------
def page_semantic_search(docs: List[DocumentRecord], rag_pipeline: RAGPipeline) -> None:
    render_page_header(
        "Semantic Search",
        "Search document passages by meaning using Sentence Transformers & FAISS cosine similarity (runs locally — no API key required).",
    )

    if not docs:
        render_empty_state(
            "🔍",
            "No documents indexed yet",
            "Upload PDFs in Upload & Library to enable semantic vector search.",
        )
        return

    doc_map = {d.doc_id: d for d in docs}
    s1, s2, s3 = st.columns([3.0, 1.0, 1.0])
    with s1:
        selected_ids = st.multiselect(
            "Search Scope",
            options=list(doc_map.keys()),
            default=list(doc_map.keys()),
            format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count}p)",
        )
    with s2:
        top_k = st.number_input("Max Results", min_value=1, max_value=20, value=6)
    with s3:
        min_score = st.slider("Min Score", 0.0, 0.85, 0.15, 0.05)

    with st.form("semantic_search_form", clear_on_submit=False):
        q1, q2 = st.columns([5, 1.1])
        with q1:
            query = st.text_input(
                "Semantic query",
                placeholder="e.g., neural network training challenges, financial risk factors, project conclusions...",
                label_visibility="collapsed",
            )
        with q2:
            submitted = st.form_submit_button("🔍 Search", type="primary", width="stretch")

    if submitted:
        if not selected_ids:
            st.warning("Select at least one document to search.")
        elif not query.strip():
            st.warning("Please enter a search phrase.")
        else:
            with st.spinner("Embedding query & searching isolated FAISS indices..."):
                try:
                    results = rag_pipeline.semantic_search(
                        query=query.strip(),
                        doc_ids=selected_ids,
                        top_k=int(top_k),
                        min_score=float(min_score),
                    )
                    if not results:
                        st.info("No passages met the minimum similarity score. Try lowering the threshold or broadening your query.")
                    else:
                        st.success(f"Found **{len(results)}** semantically relevant passage(s) for *\"{query.strip()}\"*.")
                        st.session_state["search_history"].insert(0, {"query": query.strip(), "count": len(results)})
                        st.session_state["search_history"] = st.session_state["search_history"][:5]
                        for idx, res in enumerate(results, start=1):
                            render_source_card(res.to_citation_dict(), idx)
                except (EmbeddingError, VectorStoreError, ValueError) as exc:
                    st.error(str(exc))

    if st.session_state["search_history"]:
        with st.expander("Recent Searches"):
            for item in st.session_state["search_history"]:
                st.caption(f"• **{item['query']}** — {item['count']} result(s)")


# ------------------------------------------------------------------------------
# Page 6: AI Quiz Studio
# ------------------------------------------------------------------------------
def page_quiz(docs: List[DocumentRecord], llm_client: GeminiClient, quiz_gen: QuizGenerator) -> None:
    render_page_header(
        "AI Quiz Studio",
        "Generate interactive multiple-choice quizzes at Easy, Medium, or Hard difficulty with instant grading and page-linked explanations.",
    )

    if not docs:
        render_empty_state(
            "🧠",
            "Upload a PDF to generate quizzes",
            "Quiz Studio creates grounded MCQs directly from your indexed document chunks.",
        )
        return

    if not llm_client.is_configured:
        render_missing_key_banner()

    doc_map = {d.doc_id: d for d in docs}
    c1, c2, c3, c4 = st.columns([2.5, 1.15, 1.15, 1.2])
    with c1:
        doc_id = st.selectbox(
            "Source Document",
            options=list(doc_map.keys()),
            format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count}p)",
        )
    with c2:
        difficulty = st.selectbox("Difficulty", options=DIFFICULTY_LEVELS, index=1)
    with c3:
        num_q = st.slider("Questions", min_value=3, max_value=12, value=5)
    with c4:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        gen_btn = st.button("⚡ Generate Quiz", type="primary", width="stretch")

    if gen_btn:
        selected_doc = doc_map[doc_id]
        with st.spinner(f"Generating {num_q} {difficulty} MCQs from '{selected_doc.filename}'..."):
            try:
                questions = quiz_gen.generate_quiz(
                    doc_id=doc_id,
                    doc_name=selected_doc.filename,
                    num_questions=int(num_q),
                    difficulty=difficulty,
                )
                st.session_state["quiz_version"] = int(st.session_state.get("quiz_version", 0)) + 1
                st.session_state["quiz_state"] = {
                    "doc_id": doc_id,
                    "doc_name": selected_doc.filename,
                    "difficulty": difficulty,
                    "questions": [q.to_dict() for q in questions],
                    "submitted": False,
                    "answers": {},
                    "version": st.session_state["quiz_version"],
                }
                st.toast(f"Generated {len(questions)} quiz questions!", icon="🧠")
            except MissingAPIKeyError as exc:
                st.warning(str(exc))
            except (LLMError, VectorStoreError, ValueError) as exc:
                st.error(str(exc))

    quiz = st.session_state.get("quiz_state") or {}
    questions_raw = quiz.get("questions") or []
    if not questions_raw:
        render_empty_state(
            "🎯",
            "No active quiz",
            "Pick a document, difficulty level, and question count above, then click Generate Quiz.",
        )
        return

    questions = [QuizQuestion(**q) for q in questions_raw]
    submitted = bool(quiz.get("submitted", False))

    st.markdown(
        f'<div class="dm-card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">'
        f'<div class="dm-card-title">Quiz: {html.escape(quiz["doc_name"])}</div>'
        f'<div><span class="dm-badge dm-badge-info">{quiz["difficulty"]}</span> '
        f'<span class="dm-badge dm-badge-muted">{len(questions)} Questions</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not submitted:
        with st.form("quiz_attempt_form"):
            selections = {}
            for q in questions:
                st.markdown(f"**Q{q.id}. {q.question}**")
                choice = st.radio(
                    f"Select answer for Q{q.id}",
                    options=list(range(4)),
                    format_func=lambda i, opts=q.options: f"{chr(65 + i)}.  {opts[i]}",
                    index=None,
                    key=f"quiz_q_{quiz['doc_id']}_{quiz.get('version', 0)}_{q.id}",
                    label_visibility="collapsed",
                )
                selections[q.id] = choice
                st.markdown("<hr style='margin:0.75rem 0; border-color:#E2E8F0;'>", unsafe_allow_html=True)

            submit_quiz = st.form_submit_button("✅ Submit & Grade Quiz", type="primary")
            if submit_quiz:
                unanswered = [qid for qid, ans in selections.items() if ans is None]
                if unanswered:
                    st.warning(f"Please answer all questions before submitting (remaining: Q{', Q'.join(map(str, unanswered))}).")
                else:
                    quiz["answers"] = selections
                    quiz["submitted"] = True
                    st.session_state["quiz_state"] = quiz
                    st.rerun()
    else:
        answers = quiz.get("answers", {})
        correct_count = sum(1 for q in questions if answers.get(q.id) == q.correct_index)
        pct = int(round((correct_count / len(questions)) * 100))
        remark = (
            "Outstanding mastery!" if pct >= 85
            else "Strong comprehension!" if pct >= 65
            else "Good attempt — review the explanations below."
        )

        st.markdown(
            f"""
            <div class="dm-quiz-score">
                <div>
                    <h2>Score: {correct_count} / {len(questions)} ({pct}%)</h2>
                    <p>{remark}</p>
                </div>
                <span class="dm-badge dm-badge-info" style="font-size:0.85rem; padding:0.4rem 0.9rem;">
                    {quiz["difficulty"]} Level
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for q in questions:
            user_idx = answers.get(q.id)
            is_right = user_idx == q.correct_index
            badge = (
                '<span class="dm-badge dm-badge-success">✓ Correct</span>'
                if is_right
                else '<span class="dm-badge dm-badge-danger">✗ Incorrect</span>'
            )
            st.markdown(
                f"""
                <div class="dm-card" style="border-left: 4px solid {'#059669' if is_right else '#DC2626'};">
                    <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.5rem;">
                        <div class="dm-card-title">Q{q.id}. {html.escape(q.question)}</div>
                        {badge}
                    </div>
                    <p class="dm-card-desc" style="margin-top:0.45rem;">
                        <strong>Your answer:</strong> {chr(65 + user_idx)}. {html.escape(q.options[user_idx])}<br>
                        <strong>Correct answer:</strong> {chr(65 + q.correct_index)}. {html.escape(q.options[q.correct_index])}<br>
                        <strong>Explanation:</strong> {html.escape(q.explanation)}
                        &nbsp;<span class="dm-source-page">{html.escape(q.page_reference)}</span>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.button("🔄 Retake Quiz"):
            quiz["submitted"] = False
            quiz["answers"] = {}
            st.session_state["quiz_state"] = quiz
            st.rerun()


# ------------------------------------------------------------------------------
# Page 7: Document Comparison
# ------------------------------------------------------------------------------
def page_compare(
    cfg,
    doc_manager: DocumentManager,
    docs: List[DocumentRecord],
    llm_client: GeminiClient,
    comparator: DocumentComparator,
) -> None:
    render_page_header(
        "Document Comparison",
        "Compare two PDFs side-by-side with quantitative vector similarity metrics and AI qualitative analysis.",
    )

    if not llm_client.is_configured:
        render_missing_key_banner()

    # Optional quick upload directly from comparison view
    with st.expander("➕ Quickly upload new PDF(s) to compare", expanded=len(docs) < 2):
        quick_files = st.file_uploader(
            "Upload 1 or 2 PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key="compare_uploader",
        )
        if quick_files and st.button("Index for Comparison"):
            cmp_results = []
            with st.spinner("Extracting, embedding, and indexing uploaded PDF(s)..."):
                for f in quick_files:
                    try:
                        rec, is_new = doc_manager.ingest_pdf(filename=f.name, file_bytes=f.getvalue())
                        if is_new:
                            cmp_results.append(("success", f"Indexed **{rec.filename}** ({rec.page_count} pages, {rec.chunk_count} chunks)."))
                        else:
                            cmp_results.append(("info", f"**{f.name}** is already indexed (`{rec.filename}`)."))
                    except Exception as exc:
                        cmp_results.append(("error", f"Could not index '{f.name}': {exc}"))
            st.session_state["last_compare_upload_results"] = cmp_results
            st.rerun()

        if st.session_state.get("last_compare_upload_results"):
            for lvl, msg in st.session_state["last_compare_upload_results"]:
                if lvl == "success":
                    st.success(msg)
                elif lvl == "info":
                    st.info(msg)
                else:
                    st.error(msg)
            if st.button("Dismiss notices", key="dismiss_cmp_notices"):
                st.session_state["last_compare_upload_results"] = []
                st.rerun()

    if len(docs) < 2:
        render_empty_state(
            "⚖️",
            "Upload at least 2 PDFs to compare",
            "DocuMind AI compares document topics, similarities, differences, and cosine similarity across their isolated vector spaces.",
        )
        return

    doc_map = {d.doc_id: d for d in docs}
    keys = list(doc_map.keys())
    c1, c2 = st.columns(2)
    with c1:
        doc_a_id = st.selectbox(
            "Document A",
            options=keys,
            index=0,
            format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count}p)",
        )
    with c2:
        doc_b_id = st.selectbox(
            "Document B",
            options=keys,
            index=1 if len(keys) > 1 else 0,
            format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count}p)",
        )

    include_llm = st.checkbox(
        "Include Gemini qualitative comparison report (topics, similarities, differences, synthesis)",
        value=llm_client.is_configured,
        disabled=not llm_client.is_configured,
    )

    if st.button("⚖️ Compare Documents", type="primary"):
        if doc_a_id == doc_b_id:
            st.warning("Please choose two different documents.")
        else:
            with st.spinner("Computing vector similarity metrics and analyzing both documents..."):
                try:
                    report = comparator.compare(
                        doc_a_id=doc_a_id,
                        doc_a_name=doc_map[doc_a_id].filename,
                        doc_b_id=doc_b_id,
                        doc_b_name=doc_map[doc_b_id].filename,
                        include_llm_analysis=include_llm and llm_client.is_configured,
                    )
                    st.session_state["compare_result"] = report
                    st.toast("Comparison complete!", icon="⚖️")
                except (LLMError, MissingAPIKeyError, VectorStoreError, ValueError) as exc:
                    st.error(str(exc))

    report = st.session_state.get("compare_result")
    if report:
        m = report.metrics
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            render_kpi_card("Semantic Similarity", f"{m.overall_similarity * 100:.1f}%", "Centroid cosine similarity", "blue")
        with mc2:
            render_kpi_card("A → B Coverage", f"{m.avg_best_match_a_to_b * 100:.1f}%", f"Avg best match for {report.doc_a_name[:22]}", "sky")
        with mc3:
            render_kpi_card("B → A Coverage", f"{m.avg_best_match_b_to_a * 100:.1f}%", f"Avg best match for {report.doc_b_name[:22]}", "navy")

        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

        if report.markdown_report:
            st.markdown(report.markdown_report)
            st.download_button(
                "⬇ Download Comparison Report (.md)",
                data=f"# Document Comparison\n**A:** {report.doc_a_name}  \n**B:** {report.doc_b_name}\n\n{report.markdown_report}",
                file_name="documind_comparison_report.md",
                mime="text/markdown",
            )

        if m.top_matching_pairs:
            with st.expander(f"Top {len(m.top_matching_pairs)} Semantically Similar Passage Pairs (FAISS / NumPy)"):
                for idx, pair in enumerate(m.top_matching_pairs, start=1):
                    st.markdown(f"**Pair {idx}** — Cosine Similarity: `{pair['score']:.3f}`")
                    pa, pb = st.columns(2)
                    with pa:
                        st.markdown(
                            f'<div class="dm-source-card"><div class="dm-source-meta">{html.escape(report.doc_a_name)} '
                            f'<span class="dm-source-page">Page {pair["page_a"]}</span></div>'
                            f'<div class="dm-source-body" style="margin-top:0.35rem;">{html.escape(pair["excerpt_a"])}...</div></div>',
                            unsafe_allow_html=True,
                        )
                    with pb:
                        st.markdown(
                            f'<div class="dm-source-card" style="border-left-color:#0284C7;">'
                            f'<div class="dm-source-meta">{html.escape(report.doc_b_name)} '
                            f'<span class="dm-source-page">Page {pair["page_b"]}</span></div>'
                            f'<div class="dm-source-body" style="margin-top:0.35rem;">{html.escape(pair["excerpt_b"])}...</div></div>',
                            unsafe_allow_html=True,
                        )


# ------------------------------------------------------------------------------
# Page 8: API & Settings
# ------------------------------------------------------------------------------
def page_settings(cfg, llm_client: GeminiClient, emb_service: EmbeddingService) -> None:
    render_page_header(
        "API & Engine Settings",
        "Configure your Gemini API key, model selection, and RAG chunking/retrieval defaults. Keys are never hardcoded or logged.",
    )

    col_left, col_right = st.columns([1.45, 1.0])
    with col_left:
        st.markdown("#### Gemini API Configuration")
        if llm_client.is_configured:
            st.success(f"✅ **API Key Detected** — Active model: `{cfg.gemini_model}`")
        else:
            st.warning("⚠️ **No Gemini API Key Found.** Live Chat, Summarization, Quiz Studio, and AI Comparison require a valid key.")

        session_key = st.text_input(
            "Session-Only Gemini API Key (optional override)",
            value=st.session_state.get("session_api_key", ""),
            type="password",
            placeholder="AIza...",
            help="Stored only in this browser session's memory — never written to disk or committed to Git.",
        )
        model_choice = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_GEMINI_MODELS,
            index=AVAILABLE_GEMINI_MODELS.index(st.session_state["session_model"])
            if st.session_state["session_model"] in AVAILABLE_GEMINI_MODELS
            else 0,
        )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("💾 Apply Session Settings", type="primary", width="stretch"):
                st.session_state["session_api_key"] = session_key.strip()
                st.session_state["session_model"] = model_choice
                st.toast("Session settings updated!", icon="✅")
                st.rerun()
        with b2:
            if st.button("🔌 Test Gemini Connection", width="stretch"):
                test_client = GeminiClient(
                    api_key=session_key.strip() or cfg.gemini_api_key,
                    model=model_choice,
                )
                with st.spinner("Testing live connection to Gemini API..."):
                    ok, message = test_client.test_connection()
                if ok:
                    st.success(message)
                else:
                    st.error(message)

        st.markdown("#### RAG & Chunking Parameters")
        p1, p2 = st.columns(2)
        with p1:
            new_chunk_size = st.slider("Chunk Size (chars)", 400, 2000, int(st.session_state["chunk_size"]), 100)
            st.session_state["chunk_size"] = new_chunk_size
        with p2:
            max_ov = min(600, new_chunk_size // 2)
            new_overlap = st.slider("Chunk Overlap (chars)", 0, max_ov, min(int(st.session_state["chunk_overlap"]), max_ov), 50)
            st.session_state["chunk_overlap"] = new_overlap
        st.caption("Chunking changes apply to newly uploaded PDFs. Existing indices keep their original chunking.")

    with col_right:
        st.markdown("#### How to Configure `.env`")
        st.markdown(
            """
            <div class="dm-card">
                <p class="dm-card-desc">
                    1. Get a key from <a href="https://aistudio.google.com/apikey" target="_blank">Google AI Studio</a>.<br><br>
                    2. Copy <code>.env.example</code> to <code>.env</code> in the project root.<br><br>
                    3. Set your key:<br>
                    <code>GEMINI_API_KEY=your_real_key</code><br><br>
                    4. Restart Streamlit. The <code>.env</code> file is already listed in <code>.gitignore</code> so it will never be committed.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Embedding Engine")
        st.markdown(
            f"""
            <div class="dm-card">
                <div class="dm-card-title">{html.escape(cfg.embedding_model)}</div>
                <p class="dm-card-desc">
                    Status: <strong>{'Loaded in RAM' if emb_service.is_loaded else 'Lazy-load (loads on first index/search)'}</strong><br>
                    Vector Index: <strong>FAISS IndexFlatIP (cosine)</strong><br>
                    Max Upload Size: <strong>{cfg.max_file_size_mb} MB per PDF</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# Main Entrypoint
# ------------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    (
        cfg,
        doc_manager,
        vector_store,
        emb_service,
        llm_client,
        rag_pipeline,
        summarizer,
        quiz_gen,
        comparator,
    ) = build_services()

    docs = doc_manager.list_documents()
    selected_page = render_sidebar(cfg, docs, llm_client)

    if selected_page == NAV_ITEMS[0]:
        page_overview(cfg, doc_manager, docs, llm_client)
    elif selected_page == NAV_ITEMS[1]:
        page_upload(cfg, doc_manager, docs)
    elif selected_page == NAV_ITEMS[2]:
        page_chat(cfg, docs, llm_client, rag_pipeline)
    elif selected_page == NAV_ITEMS[3]:
        page_summarizer(docs, llm_client, summarizer)
    elif selected_page == NAV_ITEMS[4]:
        page_semantic_search(docs, rag_pipeline)
    elif selected_page == NAV_ITEMS[5]:
        page_quiz(docs, llm_client, quiz_gen)
    elif selected_page == NAV_ITEMS[6]:
        page_compare(cfg, doc_manager, docs, llm_client, comparator)
    elif selected_page == NAV_ITEMS[7]:
        page_settings(cfg, llm_client, emb_service)


if __name__ == "__main__":
    main()
