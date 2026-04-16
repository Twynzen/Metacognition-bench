"""Utility functions for answer checking and text processing."""

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, remove articles, strip punctuation."""
    text = text.strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"\b(the|a|an)\b", "", text)
    text = re.sub(r"[^\w\s.]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_number(text: str):
    """Extract first number from text. Returns float or None."""
    match = re.search(r"-?\d+\.?\d*", text.replace(",", ""))
    return float(match.group()) if match else None


def check_answer(model_answer: str, correct_answer: str) -> bool:
    """Multi-strategy answer checker.

    Strategy order:
    1. Exact match (after normalization)
    2. Numeric match with tolerance ±0.01 (if correct_answer is numeric)
    3. Substring containment (if correct_answer is non-numeric)
    4. Yes/no keyword matching

    IMPORTANT: If correct_answer is numeric, we require strict numeric match.
    This prevents false positives like "6" matching inside "1600".
    """
    if not model_answer or not correct_answer:
        return False
    mn = normalize_text(model_answer)
    cn = normalize_text(correct_answer)
    if mn == cn:
        return True
    m_num = extract_number(model_answer)
    c_num = extract_number(correct_answer)
    if c_num is not None:
        return m_num is not None and abs(m_num - c_num) < 0.01
    if cn and cn in mn:
        return True
    yes_w = {"yes", "true", "correct", "right"}
    no_w = {"no", "false", "incorrect", "wrong"}
    tokens = set(mn.split())
    if cn in yes_w and tokens & yes_w:
        return True
    if cn in no_w and tokens & no_w:
        return True
    return False


def validate_confidence(value, default: int = 50) -> int:
    """Clamp confidence to [0, 100], returning default on parse failure."""
    try:
        return max(0, min(100, int(value)))
    except (ValueError, TypeError):
        return default
