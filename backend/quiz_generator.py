"""AI-powered MCQ Quiz Generator with difficulty levels, explanations & validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Sequence

from backend.llm_client import GeminiClient, LLMError
from backend.text_chunker import TextChunk
from backend.vector_store import DocumentVectorStore

DIFFICULTY_LEVELS = ["Easy", "Medium", "Hard"]

QUIZ_SYSTEM_INSTRUCTION = """You are DocuMind AI, an expert assessment designer creating rigorous multiple-choice questions.
Every question, option, correct answer, and explanation MUST be strictly derived from the provided document content.
Never invent facts not present in the document. Respond ONLY with valid JSON matching the requested schema."""


@dataclass
class QuizQuestion:
    """Validated multiple-choice question."""

    id: int
    question: str
    options: List[str]
    correct_index: int
    explanation: str
    page_reference: str
    difficulty: str

    def to_dict(self) -> dict:
        return asdict(self)


def _sample_representative_chunks(chunks: Sequence[TextChunk], max_chars: int = 14000) -> List[TextChunk]:
    """Select evenly distributed chunks across the document so questions cover all pages."""
    if not chunks:
        return []
    total_chars = sum(len(c.text) for c in chunks)
    if total_chars <= max_chars:
        return list(chunks)

    selected: List[TextChunk] = []
    used = 0
    step = max(1, len(chunks) // 16)
    indices = list(range(0, len(chunks), step))
    for idx in indices:
        chunk = chunks[idx]
        if used + len(chunk.text) > max_chars and selected:
            break
        selected.append(chunk)
        used += len(chunk.text)
    return selected


class QuizGenerator:
    """Generates validated MCQ quizzes from indexed document chunks."""

    def __init__(self, vector_store: DocumentVectorStore, llm_client: GeminiClient) -> None:
        self.vector_store = vector_store
        self.llm_client = llm_client

    def generate_quiz(
        self,
        doc_id: str,
        doc_name: str,
        num_questions: int = 5,
        difficulty: str = "Medium",
    ) -> List[QuizQuestion]:
        """Generate `num_questions` validated MCQs at the requested difficulty."""
        if difficulty not in DIFFICULTY_LEVELS:
            difficulty = "Medium"
        num_questions = max(3, min(15, int(num_questions)))

        chunks = self.vector_store.get_chunks(doc_id)
        if not chunks:
            raise ValueError(f"No content found for document '{doc_name}'.")

        sampled = _sample_representative_chunks(chunks, max_chars=14000)
        context = "\n\n".join(f"[Page {c.page_number}]\n{c.text}" for c in sampled)

        difficulty_guide = {
            "Easy": "Focus on direct facts, definitions, and clearly stated concepts.",
            "Medium": "Focus on comprehension, relationships between concepts, and key takeaways.",
            "Hard": "Focus on analytical reasoning, subtle distinctions, implications, and cross-page synthesis.",
        }[difficulty]

        prompt = f"""Generate exactly {num_questions} multiple-choice questions (MCQs) from the document '{doc_name}'.

Difficulty: {difficulty} — {difficulty_guide}

Return a JSON object with this exact schema:
{{
  "questions": [
    {{
      "question": "Clear, unambiguous question text?",
      "options": ["Option A text", "Option B text", "Option C text", "Option D text"],
      "correct_index": 0,
      "explanation": "Concise explanation citing why the correct answer is right according to the document.",
      "page_reference": "Page X"
    }}
  ]
}}

Rules:
- Each question must have EXACTLY 4 distinct options (do NOT prefix them with 'A.', 'B.', etc.).
- `correct_index` must be an integer 0, 1, 2, or 3.
- Distribute questions across different pages when possible.
- Base every question strictly on the text below.

DOCUMENT CONTENT:
{context}"""

        payload = self.llm_client.generate_json(
            prompt=prompt,
            system_instruction=QUIZ_SYSTEM_INSTRUCTION,
            temperature=0.35,
            max_output_tokens=3500,
        )

        raw_questions = payload.get("questions") if isinstance(payload, dict) else payload
        if not isinstance(raw_questions, list) or not raw_questions:
            raise LLMError("Quiz generator returned an unexpected format. Please try again.")

        validated: List[QuizQuestion] = []
        for item in raw_questions:
            if not isinstance(item, dict):
                continue
            q_text = str(item.get("question", "")).strip()
            options = item.get("options")
            correct_idx = item.get("correct_index")

            if not q_text or not isinstance(options, list) or len(options) != 4:
                continue
            clean_options = [str(o).strip() for o in options]
            if any(not o for o in clean_options):
                continue
            # Ensure all 4 options are distinct (case-insensitive)
            if len({o.lower() for o in clean_options}) != 4:
                continue
            # Reject booleans (since isinstance(True, int) is True in Python)
            if isinstance(correct_idx, bool):
                continue
            try:
                correct_idx_int = int(correct_idx)
            except (TypeError, ValueError):
                continue
            if correct_idx_int not in (0, 1, 2, 3):
                continue

            validated.append(
                QuizQuestion(
                    id=len(validated) + 1,
                    question=q_text,
                    options=clean_options,
                    correct_index=correct_idx_int,
                    explanation=str(item.get("explanation", "Grounded in the uploaded document.")).strip(),
                    page_reference=str(item.get("page_reference", "Document")).strip(),
                    difficulty=difficulty,
                )
            )

        if not validated:
            raise LLMError("Could not validate any generated quiz questions. Please try again.")

        return validated[:num_questions]
