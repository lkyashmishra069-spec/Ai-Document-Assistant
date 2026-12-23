"""Smart document summarization supporting Executive, Detailed, Section-Wise & Key Findings modes."""

from __future__ import annotations

from typing import List, Sequence

from backend.llm_client import GeminiClient
from backend.text_chunker import TextChunk
from backend.vector_store import DocumentVectorStore

SUMMARY_MODES = {
    "executive": "Executive Summary",
    "detailed": "Detailed Summary",
    "section_wise": "Section-Wise Summary",
    "key_findings": "Key Points, Findings & Conclusions",
}

SUMMARIZER_SYSTEM_INSTRUCTION = """You are DocuMind AI, an expert research analyst and technical summarizer.
Summarize strictly from the provided document content. Do not invent facts, numbers, or claims.
Preserve exact page references (e.g., `Page 3`) where helpful. Produce clean, well-structured Markdown."""


def _group_chunks_into_batches(chunks: Sequence[TextChunk], max_chars: int = 12000) -> List[List[TextChunk]]:
    """Pack consecutive chunks into token-friendly batches without splitting pages awkwardly."""
    batches: List[List[TextChunk]] = []
    current: List[TextChunk] = []
    current_len = 0

    for chunk in chunks:
        chunk_len = len(chunk.text) + 40
        if current and current_len + chunk_len > max_chars:
            batches.append(current)
            current = []
            current_len = 0
        current.append(chunk)
        current_len += chunk_len

    if current:
        batches.append(current)
    return batches


def _format_chunk_group(chunks: Sequence[TextChunk]) -> str:
    lines = []
    for c in chunks:
        heading = f" | Heading: {c.section_heading}" if c.section_heading else ""
        lines.append(f"[Page {c.page_number}{heading}]\n{c.text}")
    return "\n\n".join(lines)


class DocumentSummarizer:
    """Generates multi-level summaries using direct or map-reduce Gemini prompting."""

    def __init__(self, vector_store: DocumentVectorStore, llm_client: GeminiClient) -> None:
        self.vector_store = vector_store
        self.llm_client = llm_client

    def summarize(self, doc_id: str, doc_name: str, mode: str = "executive") -> str:
        """Generate a structured Markdown summary in the selected mode."""
        if mode not in SUMMARY_MODES:
            raise ValueError(f"Unsupported summary mode '{mode}'. Choose from {list(SUMMARY_MODES)}.")

        chunks = self.vector_store.get_chunks(doc_id)
        if not chunks:
            raise ValueError(f"No indexed text found for document '{doc_name}'.")

        total_chars = sum(len(c.text) for c in chunks)

        # For large documents (> 18k chars), compress via map step first so we stay concise & grounded
        if total_chars > 18000:
            batches = _group_chunks_into_batches(chunks, max_chars=12000)
            # Cap extremely massive documents gracefully at 8 evenly sampled batches
            if len(batches) > 8:
                step = len(batches) / 8
                batches = [batches[int(i * step)] for i in range(8)]

            partial_notes: List[str] = []
            for idx, batch in enumerate(batches, start=1):
                page_start = batch[0].page_number
                page_end = batch[-1].page_number
                map_prompt = (
                    f"Extract the core facts, arguments, data points, headings, and conclusions from "
                    f"Part {idx} (Pages {page_start}–{page_end}) of '{doc_name}'. "
                    f"Keep page numbers referenced.\n\n{_format_chunk_group(batch)}"
                )
                note = self.llm_client.generate_text(
                    prompt=map_prompt,
                    system_instruction=SUMMARIZER_SYSTEM_INSTRUCTION,
                    temperature=0.15,
                    max_output_tokens=900,
                )
                partial_notes.append(f"### Segment {idx} (Pages {page_start}–{page_end})\n{note}")

            source_material = "\n\n".join(partial_notes)
        else:
            source_material = _format_chunk_group(chunks)

        final_prompt = self._build_mode_prompt(doc_name=doc_name, mode=mode, content=source_material)
        return self.llm_client.generate_text(
            prompt=final_prompt,
            system_instruction=SUMMARIZER_SYSTEM_INSTRUCTION,
            temperature=0.2,
            max_output_tokens=2400,
        )

    @staticmethod
    def _build_mode_prompt(doc_name: str, mode: str, content: str) -> str:
        if mode == "executive":
            instruction = (
                f"Create a crisp, executive-ready summary of '{doc_name}'. Include:\n"
                "1. **One-Paragraph Overview** (purpose & main message)\n"
                "2. **5–7 High-Impact Takeaways** (bullet points)\n"
                "3. **Who This Document Matters To / Recommended Next Step**"
            )
        elif mode == "detailed":
            instruction = (
                f"Write a thorough, well-organized detailed summary of '{doc_name}'. "
                "Cover all major themes, methodology/context, supporting evidence, key metrics, "
                "arguments, limitations, and conclusions. Cite page numbers where relevant."
            )
        elif mode == "section_wise":
            instruction = (
                f"Produce a **section-wise summary** of '{doc_name}'. "
                "Organize clearly using logical headings and page ranges (e.g., `### Section Title (Pages X–Y)`). "
                "For each section, summarize its main purpose and key details in concise bullets."
            )
        else:  # key_findings
            instruction = (
                f"Extract structured insights from '{doc_name}' using these exact sections:\n"
                "### Key Points\n"
                "### Core Findings & Evidence\n"
                "### Notable Numbers, Dates & Terms\n"
                "### Conclusions & Implications\n"
                "Cite exact page numbers for each item where available."
            )

        return f"{instruction}\n\nDOCUMENT CONTENT:\n{content}"
