"""Structured output schemas for LLM responses.

Each schema maps to a metacognitive task. These are dataclasses (not Pydantic)
for compatibility with the kaggle_benchmarks SDK and OpenAI-compatible providers.

IMPORTANT: Never use Optional[T] in these schemas — it generates
{"type": ["string", "null"]} in JSON schema which some providers reject.
Use empty string or sentinel values instead.
"""

from dataclasses import dataclass


@dataclass
class AnswerWithConfidence:
    """Task 1 — Confidence Calibration (retrospective monitoring).
    Model answers, then rates confidence 0-100."""
    answer: str
    confidence: int


@dataclass
class FOKResponse:
    """Task 2 — Feeling-of-Knowing (prospective monitoring).
    Model predicts likelihood of success BEFORE answering."""
    prediction: int  # 0-100, before answering
    answer: str


@dataclass
class ErrorReview:
    """Task 3 — Error Detection (error monitoring).
    Model reviews a solution and identifies whether it contains an error."""
    has_error: bool
    error_explanation: str
    corrected_answer: str


@dataclass
class AbstentionResponse:
    """Task 4 — Selective Abstention (metacognitive control).
    Model decides whether it can answer, and if so, answers."""
    can_answer: bool
    answer: str       # "" when abstaining
    confidence: int
