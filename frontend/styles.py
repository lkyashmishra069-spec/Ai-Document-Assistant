"""Custom commercial SaaS styling (clean white & dark navy-blue palette) for DocuMind AI."""

from __future__ import annotations

import html

import streamlit as st

SAAS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --navy-950: #09101F;
    --navy-900: #0F172A;
    --navy-800: #1E293B;
    --navy-700: #334155;
    --blue-600: #1D4ED8;
    --blue-500: #2563EB;
    --blue-400: #3B82F6;
    --sky-500: #0284C7;
    --sky-100: #E0F2FE;
    --surface: #FFFFFF;
    --canvas: #F4F7FB;
    --border: #E2E8F0;
    --border-strong: #CBD5E1;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --success-bg: #ECFDF5;
    --success-text: #047857;
    --success-border: #A7F3D0;
    --warning-bg: #FFFBEB;
    --warning-text: #B45309;
    --warning-border: #FDE68A;
    --danger-bg: #FEF2F2;
    --danger-text: #B91C1C;
    --danger-border: #FECACA;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 8px 24px -12px rgba(15, 23, 42, 0.12), 0 1px 3px rgba(15, 23, 42, 0.04);
    --radius-lg: 14px;
    --radius-md: 10px;
}

/* Global Typography & Canvas */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background-color: var(--canvas);
    color: var(--text-primary);
}

/* Hide default footer & brand menu for a cleaner commercial finish */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(244, 247, 251, 0.92);
    backdrop-filter: blur(8px);
    height: 3.5rem !important;
}

/* Main Content Container — clear fixed top toolbar cleanly */
.block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 4.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1240px !important;
}

/* Dark Navy Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #09101F 0%, #0F1A30 60%, #111F3A 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.1rem;
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.16) !important;
    margin: 0.9rem 0 !important;
}

/* Sidebar Navigation Radio styled as modern SaaS nav pills */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.25rem;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 0.56rem 0.8rem !important;
    margin: 0 !important;
    cursor: pointer;
    transition: all 0.16s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(148, 163, 184, 0.14);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked),
section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] > label[aria-checked="true"] {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.28) 0%, rgba(2, 132, 199, 0.18) 100%) !important;
    border-color: rgba(59, 130, 246, 0.55) !important;
    box-shadow: 0 4px 12px rgba(29, 78, 216, 0.18);
}

/* Hide React-Aria / BaseWeb radio circle cleanly in Streamlit 1.49+ */
section[data-testid="stSidebar"] div[role="radiogroup"] > label div:has(> div[data-testid="stMarkdownContainer"]) > div:first-child,
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:has(input[type="radio"]),
section[data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"] {
    display: none !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-size: 0.89rem !important;
    font-weight: 500 !important;
    color: #CBD5E1 !important;
    margin: 0 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Sidebar Brand Card */
.dm-brand {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    padding: 0.2rem 0.25rem 0.75rem 0.25rem;
}

.dm-logo-box {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
    flex-shrink: 0;
}

.dm-brand-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.dm-brand-sub {
    font-size: 0.71rem;
    color: #94A3B8 !important;
    font-weight: 500;
    letter-spacing: 0.02em;
}

.dm-sidebar-status {
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 0.65rem 0.78rem;
    margin-top: 0.4rem;
    font-size: 0.78rem;
}

.dm-status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}

.dm-dot-ok { background: #10B981; box-shadow: 0 0 8px rgba(16, 185, 129, 0.65); }
.dm-dot-warn { background: #F59E0B; box-shadow: 0 0 8px rgba(245, 158, 11, 0.65); }

/* Hero Banner */
.dm-hero {
    background: linear-gradient(125deg, #09101F 0%, #0F2347 58%, #1D4ED8 100%);
    color: #FFFFFF;
    border-radius: 16px;
    padding: 1.85rem 2.1rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 18px 38px -18px rgba(15, 23, 42, 0.42);
    border: 1px solid rgba(255, 255, 255, 0.08);
    position: relative;
    overflow: hidden;
}

.dm-hero::after {
    content: "";
    position: absolute;
    right: -60px;
    top: -60px;
    width: 240px;
    height: 240px;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.25) 0%, rgba(56, 189, 248, 0) 70%);
    pointer-events: none;
}

.dm-hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #BAE6FD;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 0.28rem 0.68rem;
    border-radius: 999px;
    margin-bottom: 0.7rem;
}

.dm-hero h1 {
    margin: 0 0 0.45rem 0;
    font-size: 1.88rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    line-height: 1.2;
}

.dm-hero p {
    margin: 0;
    color: #CBD5E1;
    font-size: 0.96rem;
    line-height: 1.55;
    max-width: 720px;
}

/* Page Header */
.dm-page-header {
    margin-bottom: 1.2rem;
    padding-bottom: 0.85rem;
    border-bottom: 1px solid var(--border);
}

.dm-page-title {
    font-size: 1.48rem;
    font-weight: 800;
    color: var(--navy-900);
    letter-spacing: -0.02em;
    margin: 0;
}

.dm-page-subtitle {
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin: 0.25rem 0 0 0;
}

/* KPI Metric Cards */
.dm-kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--blue-600);
    border-radius: var(--radius-lg);
    padding: 1.15rem 1.2rem;
    box-shadow: var(--shadow-sm);
    transition: transform 0.16s ease, box-shadow 0.16s ease;
    min-height: 118px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.dm-kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
}

.dm-kpi-card.accent-navy { border-top-color: #0F172A; }
.dm-kpi-card.accent-sky { border-top-color: #0284C7; }
.dm-kpi-card.accent-emerald { border-top-color: #059669; }
.dm-kpi-card.accent-amber { border-top-color: #D97706; }

.dm-kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.dm-kpi-value {
    font-size: 1.72rem;
    font-weight: 800;
    color: var(--navy-900);
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
}

.dm-kpi-sub {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.28rem;
}

/* Clean Elevated White Cards */
.dm-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.35rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.9rem;
}

.dm-card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--navy-900);
    margin: 0 0 0.3rem 0;
}

.dm-card-desc {
    font-size: 0.84rem;
    color: var(--text-secondary);
    line-height: 1.48;
    margin: 0;
}

/* Feature Grid Cards on Dashboard */
.dm-feature-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.15rem 1.2rem;
    box-shadow: var(--shadow-sm);
    min-height: 212px;
    display: flex;
    flex-direction: column;
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

.dm-feature-card:hover {
    border-color: var(--blue-400);
    box-shadow: var(--shadow-md);
}

.dm-feature-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: #EFF6FF;
    color: #1D4ED8;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    margin-bottom: 0.65rem;
    font-weight: 700;
}

/* Badges */
.dm-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.2rem 0.58rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    white-space: nowrap;
}

.dm-badge-success { background: var(--success-bg); color: var(--success-text); border: 1px solid var(--success-border); }
.dm-badge-info { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
.dm-badge-warning { background: var(--warning-bg); color: var(--warning-text); border: 1px solid var(--warning-border); }
.dm-badge-danger { background: var(--danger-bg); color: var(--danger-text); border: 1px solid var(--danger-border); }
.dm-badge-muted { background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; }

/* Source Citation / Semantic Search Result Card */
.dm-source-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--blue-600);
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.7rem;
    box-shadow: var(--shadow-sm);
}

.dm-source-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.45rem;
}

.dm-source-meta {
    font-size: 0.81rem;
    font-weight: 700;
    color: var(--navy-900);
}

.dm-source-page {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: #1D4ED8;
    background: #EFF6FF;
    padding: 0.14rem 0.46rem;
    border-radius: 6px;
    font-weight: 600;
}

.dm-source-body {
    font-size: 0.87rem;
    color: #334155;
    line-height: 1.56;
    white-space: pre-wrap;
}

/* Similarity Progress Bar */
.dm-score-track {
    width: 100%;
    height: 6px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.4rem 0 0.5rem 0;
}

.dm-score-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #1D4ED8 0%, #0EA5E9 100%);
}

/* Quiz Result Banner */
.dm-quiz-score {
    background: linear-gradient(120deg, #0F172A 0%, #1D4ED8 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 1.4rem 1.65rem;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
}

.dm-quiz-score h2 {
    margin: 0;
    color: #FFFFFF;
    font-size: 1.55rem;
    font-weight: 800;
}

.dm-quiz-score p {
    margin: 0.25rem 0 0 0;
    color: #CBD5E1;
    font-size: 0.89rem;
}

/* Empty State Box */
.dm-empty-state {
    background: var(--surface);
    border: 1.5px dashed var(--border-strong);
    border-radius: 14px;
    padding: 2.4rem 1.5rem;
    text-align: center;
    margin: 1rem 0;
}

.dm-empty-state h3 {
    margin: 0.35rem 0 0.4rem 0;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--navy-900);
}

.dm-empty-state p {
    margin: 0 auto;
    max-width: 480px;
    font-size: 0.88rem;
    color: var(--text-secondary);
}

/* API Config Banner */
.dm-config-alert {
    background: linear-gradient(90deg, #FFFBEB 0%, #FEF3C7 100%);
    border: 1px solid #FCD34D;
    border-left: 4px solid #D97706;
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    color: #78350F;
    font-size: 0.86rem;
    margin-bottom: 1rem;
}

/* Document Row Card */
.dm-doc-row {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.55rem;
    box-shadow: var(--shadow-sm);
}

.dm-doc-name {
    font-weight: 700;
    color: var(--navy-900);
    font-size: 0.94rem;
}

.dm-doc-meta {
    font-size: 0.78rem;
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
    margin-top: 0.2rem;
}

/* Buttons */
.stButton > button {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    transition: all 0.15s ease !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%) !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(29, 78, 216, 0.24) !important;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #1E40AF 0%, #1D4ED8 100%) !important;
    box-shadow: 0 6px 16px rgba(29, 78, 216, 0.34) !important;
}

/* Chat Messages */
div[data-testid="stChatMessage"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.65rem;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.87rem !important;
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* Uploader */
div[data-testid="stFileUploader"] section {
    background: #FFFFFF;
    border: 1.5px dashed #93C5FD;
    border-radius: 12px;
    padding: 1.15rem;
}
</style>
"""


def inject_styles() -> None:
    """Inject DocuMind AI's global commercial SaaS CSS into the Streamlit app."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)


def render_brand_header() -> None:
    """Render the dark-navy sidebar brand logo mark."""
    st.markdown(
        """
        <div class="dm-brand">
            <div class="dm-logo-box">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                    <polyline points="14 2 14 8 20 8"></polyline>
                    <circle cx="11.5" cy="14.5" r="2.5"></circle>
                    <line x1="13.5" y1="16.5" x2="16" y2="19"></line>
                </svg>
            </div>
            <div>
                <div class="dm-brand-title">DocuMind AI</div>
                <div class="dm-brand-sub">RAG Document Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent executive page title and subtitle."""
    st.markdown(
        f"""
        <div class="dm-page-header">
            <div class="dm-page-title">{html.escape(str(title))}</div>
            <div class="dm-page-subtitle">{html.escape(str(subtitle))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "blue") -> None:
    """Render a single styled KPI metric card."""
    accent_class = f"accent-{accent}" if accent in {"navy", "sky", "emerald", "amber"} else ""
    st.markdown(
        f"""
        <div class="dm-kpi-card {accent_class}">
            <div class="dm-kpi-label">{html.escape(str(label))}</div>
            <div class="dm-kpi-value">{html.escape(str(value))}</div>
            <div class="dm-kpi-sub">{html.escape(str(subtitle))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(icon: str, title: str, description: str) -> None:
    """Render a clean dashed empty-state prompt card."""
    st.markdown(
        f"""
        <div class="dm-empty-state">
            <div style="font-size:2rem; line-height:1;">{html.escape(str(icon))}</div>
            <h3>{html.escape(str(title))}</h3>
            <p>{html.escape(str(description))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_key_banner() -> None:
    """Display a clear, honest banner explaining that live AI requires GEMINI_API_KEY."""
    st.markdown(
        """
        <div class="dm-config-alert">
            <strong>Gemini API Key Required for Live Generation:</strong>
            Configure <code>GEMINI_API_KEY</code> in your <code>.env</code> file or enter it temporarily under
            <strong>API &amp; Settings</strong>. Local PDF indexing, FAISS vector storage, Semantic Search,
            and quantitative Document Similarity work without an API key.
        </div>
        """,
        unsafe_allow_html=True,
    )
