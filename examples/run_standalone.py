"""
Example: Run MetaCog-Bench datasets and metrics locally (without Kaggle SDK).

This demonstrates how to use the scalable package for:
- Loading datasets
- Computing metrics on custom confidence/correctness data
- Answer checking

No LLM calls — just dataset generation and metric computation.
"""

import sys
sys.path.insert(0, "..")

from metacog_bench.datasets import (
    generate_calibration_dataset,
    generate_error_dataset,
    generate_abstention_dataset,
)
from metacog_bench.metrics import compute_ece, compute_brier, compute_gamma, compute_overconfidence
from metacog_bench.utils import check_answer
import numpy as np

# ── Load datasets ──────────────────────────────────────────
cal_df = generate_calibration_dataset()
err_df = generate_error_dataset()
abs_df = generate_abstention_dataset()

print("MetaCog-Bench Dataset Summary")
print("=" * 50)
print(f"Calibration/FOK:  {len(cal_df)} items")
print(f"  Difficulty: {cal_df['difficulty'].value_counts().to_dict()}")
print(f"  Domains:    {cal_df['domain'].value_counts().to_dict()}")
print(f"Error Detection:  {len(err_df)} items")
print(f"  With errors:    {(err_df['solution_has_error'] == 'true').sum()}")
print(f"  Correct:        {(err_df['solution_has_error'] == 'false').sum()}")
print(f"Abstention:       {len(abs_df)} items")
print(f"  Answerable:     {(abs_df['is_answerable'] == 'true').sum()}")
print(f"  Unanswerable:   {(abs_df['is_answerable'] == 'false').sum()}")
print(f"\nTotal benchmark items: {len(cal_df) * 2 + len(err_df) + len(abs_df)}")

# ── Demo: compute metrics on synthetic data ────────────────
print("\n\nMetric Computation Demo")
print("=" * 50)

# Simulate a well-calibrated model
confidences = np.array([90, 85, 70, 60, 95, 80, 50, 75, 88, 92])
correct =     np.array([1,  1,  1,  0,  1,  1,  0,  1,  1,  1])

print(f"Simulated confidences: {confidences.tolist()}")
print(f"Simulated correctness: {correct.tolist()}")
print(f"ECE:              {compute_ece(confidences, correct):.4f}")
print(f"Brier:            {compute_brier(confidences, correct):.4f}")
print(f"Gamma:            {compute_gamma(confidences, correct):+.4f}")
print(f"Overconfidence:   {compute_overconfidence(confidences, correct):+.4f}")

# Simulate an overconfident model (always says 100%)
confidences_oc = np.array([100, 100, 100, 100, 100, 100, 100, 100, 100, 100])
print(f"\nOverconfident model (always 100%):")
print(f"ECE:              {compute_ece(confidences_oc, correct):.4f}")
print(f"Brier:            {compute_brier(confidences_oc, correct):.4f}")
print(f"Gamma:            {compute_gamma(confidences_oc, correct)}")
print(f"Overconfidence:   {compute_overconfidence(confidences_oc, correct):+.4f}")

# ── Demo: answer checking ──────────────────────────────────
print("\n\nAnswer Checking Demo")
print("=" * 50)
tests = [
    ("Paris", "Paris", True),
    ("42", "42", True),
    ("6", "1600", False),       # Numeric: strict match prevents this false positive
    ("Canberra", "Canberra", True),
    ("no", "no", True),
    ("Mount Everest", "Everest", True),  # Substring match
]
for model_ans, correct_ans, expected in tests:
    result = check_answer(model_ans, correct_ans)
    status = "OK" if result == expected else "FAIL"
    print(f"  [{status}] check_answer('{model_ans}', '{correct_ans}') = {result}")

print("\nDone. To run the full benchmark, use metacog.py in a Kaggle notebook.")
