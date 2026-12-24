"""Core utility functions, configuration loading, and validation helpers."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from dotenv import dotenv_values, load_dotenv

# Base project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDICES_DIR = DATA_DIR / "indices"
METADATA_FILE = DATA_DIR / "metadata.json"

# Ensure required runtime directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
INDICES_DIR.mkdir(parents=True, exist_ok=True)

# Load .env once at import time (does not override already-set env vars)
load_dotenv(PROJECT_ROOT / ".env", override=False)

PDF_MAGIC_BYTES = b"%PDF-"


@dataclass(frozen=True)
class AppConfig:
    """Application runtime configuration sourced from environment variables."""

    gemini_api_key: str
    gemini_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k_results: int
    min_similarity_score: float
    max_file_size_mb: int


PLACEHOLDER_API_KEYS = {"your_gemini_api_key_here", "replace_me", "none"}


def _read_streamlit_secret(name: str) -> str:
    """Safely read a key from Streamlit Cloud secrets without failing outside Streamlit."""
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        return ""
    return ""


def get_config(override_api_key: str | None = None, override_model: str | None = None) -> AppConfig:
    """Build current runtime config from env vars, `.env`, Streamlit secrets, or session overrides."""
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(env_path, override=False)

    file_values = dotenv_values(env_path) if env_path.exists() else {}

    def _setting(name: str) -> str:
        val = (os.getenv(name) or "").strip()
        if val and val.lower() not in PLACEHOLDER_API_KEYS:
            return val
        fval = (file_values.get(name) or "").strip()
        if fval and fval.lower() not in PLACEHOLDER_API_KEYS:
            return fval
        sval = _read_streamlit_secret(name)
        if sval and sval.lower() not in PLACEHOLDER_API_KEYS:
            return sval
        return ""

    env_key = _setting("GEMINI_API_KEY") or _setting("GOOGLE_API_KEY")
    api_key = (override_api_key or "").strip() or env_key
    if api_key.lower() in PLACEHOLDER_API_KEYS:
        api_key = ""

    def _int_env(name: str, default: int, min_val: int, max_val: int) -> int:
        try:
            raw = _setting(name)
            value = int(raw) if raw else default
            return max(min_val, min(max_val, value))
        except (TypeError, ValueError):
            return default

    def _float_env(name: str, default: float, min_val: float, max_val: float) -> float:
        try:
            raw = _setting(name)
            value = float(raw) if raw else default
            return max(min_val, min(max_val, value))
        except (TypeError, ValueError):
            return default

    model = (override_model or _setting("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
    embedding_model = (_setting("EMBEDDING_MODEL") or "all-MiniLM-L6-v2").strip()

    chunk_size = _int_env("CHUNK_SIZE", 1000, 200, 4000)
    chunk_overlap = _int_env("CHUNK_OVERLAP", 200, 0, min(chunk_size // 2, 1000))

    return AppConfig(
        gemini_api_key=api_key,
        gemini_model=model,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k_results=_int_env("TOP_K_RESULTS", 5, 1, 20),
        min_similarity_score=_float_env("MIN_SIMILARITY_SCORE", 0.20, 0.0, 0.99),
        max_file_size_mb=_int_env("MAX_FILE_SIZE_MB", 25, 1, 100),
    )


def format_file_size(num_bytes: int) -> str:
    """Convert byte count to human-readable string (e.g., '1.42 MB')."""
    if num_bytes < 0:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.0f} {unit}" if unit == "B" else f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} GB"


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe filename preserving the .pdf extension."""
    raw_name = Path(filename or "document.pdf").name
    stem = Path(raw_name).stem
    suffix = Path(raw_name).suffix.lower() or ".pdf"
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not safe_stem:
        safe_stem = "document"
    safe_stem = safe_stem[:100]
    return f"{safe_stem}{suffix}"


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for deduplication and integrity checks."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(filename: str, data: bytes, max_size_mb: int = 25) -> Tuple[bool, str]:
    """Validate uploaded PDF extension, emptiness, size limit, and PDF magic bytes.

    Returns:
        (is_valid, error_message)
    """
    if not filename:
        return False, "Missing filename."

    if not filename.lower().endswith(".pdf"):
        return False, f"Invalid file type for '{filename}'. Only .pdf files are supported."

    if not data:
        return False, f"'{filename}' is empty (0 bytes)."

    max_bytes = max_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        return (
            False,
            f"'{filename}' ({format_file_size(len(data))}) exceeds the {max_size_mb} MB limit.",
        )

    # PDF files normally begin with %PDF- (allow small leading whitespace/BOM tolerance)
    if PDF_MAGIC_BYTES not in data[:1024]:
        return (
            False,
            f"'{filename}' does not appear to be a valid PDF file (missing PDF header).",
        )

    return True, ""


def clean_text(text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph breaks."""
    if not text:
        return ""
    # Replace null bytes and non-printable control chars (keep newline, tab)
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Normalize CRLF / CR
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Fix hyphenated line breaks: "docu-\nment" -> "document"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse excessive spaces/tabs on a line
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing spaces per line
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def truncate_text(text: str, max_chars: int = 240) -> str:
    """Truncate text cleanly at a word boundary for UI previews."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def similarity_label(score: float) -> Tuple[str, str]:
    """Map cosine similarity score to a human-readable relevance label and CSS badge variant."""
    rounded = round(float(score), 2)
    if rounded >= 0.65:
        return "High Match", "success"
    if rounded >= 0.42:
        return "Strong Match", "info"
    if rounded >= 0.25:
        return "Moderate", "warning"
    return "Low Match", "muted"


def build_chat_export_markdown(messages: list[dict], scope_label: str) -> str:
    """Export chat transcript to a clean Markdown document."""
    lines = [
        "# DocuMind AI — Conversation Transcript",
        f"**Document Scope:** {scope_label}",
        "",
        "---",
        "",
    ]
    for msg in messages:
        role = "You" if msg.get("role") == "user" else "DocuMind AI"
        lines.append(f"### {role}")
        lines.append(msg.get("content", ""))
        sources = msg.get("sources") or []
        if sources:
            lines.append("")
            lines.append("**Sources Cited:**")
            for idx, src in enumerate(sources, start=1):
                lines.append(
                    f"- [{idx}] `{src.get('doc_name', 'Document')}` — Page {src.get('page_number', '?')} "
                    f"(Relevance: {src.get('score', 0.0):.2f})"
                )
        lines.extend(["", "---", ""])
    return "\n".join(lines)
