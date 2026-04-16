"""
MetaCog-Bench — Does AI Know What It Doesn't Know?

A benchmark for evaluating metacognitive abilities in large language models.
Tests 4 abilities: confidence calibration, feeling-of-knowing, error detection,
and selective abstention. Grounded in cognitive science paradigms.

Author: Daniel Castiblanco — Sendell Corp
License: CC0
"""

__version__ = "0.1.0"
__author__ = "Daniel Castiblanco"

from metacog_bench.schemas import AnswerWithConfidence, FOKResponse, ErrorReview, AbstentionResponse
from metacog_bench.metrics import compute_ece, compute_brier, compute_gamma
from metacog_bench.utils import check_answer, normalize_text, extract_number, validate_confidence
