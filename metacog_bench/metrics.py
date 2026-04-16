"""Metacognitive evaluation metrics.

All metrics are computed post-hoc from raw confidence/correctness pairs.
They measure different aspects of metacognitive ability:

- ECE: How well-calibrated is the model's confidence? (Guo et al., 2017)
- Brier: Overall calibration quality as proper scoring rule (Brier, 1950)
- Gamma: Can the model discriminate easy from hard items? (Goodman-Kruskal)
- Overconfidence Index: Directional miscalibration (positive = overconfident)
"""

import numpy as np


def compute_ece(confidences, correct, n_bins: int = 10) -> float:
    """Expected Calibration Error with equal-width bins.

    Args:
        confidences: Array of confidence values in [0, 100]
        correct: Array of binary correctness values (0 or 1)
        n_bins: Number of equal-width bins (default 10)

    Returns:
        ECE value in [0, 1]. Lower is better.

    Reference: Guo et al. (2017) "On Calibration of Modern Neural Networks"
    """
    confs = np.asarray(confidences, dtype=float) / 100.0
    correct = np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confs[mask].mean()
        bin_acc = correct[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


def compute_brier(confidences, correct) -> float:
    """Brier score: mean squared error between confidence and correctness.

    Args:
        confidences: Array of confidence values in [0, 100]
        correct: Array of binary correctness values (0 or 1)

    Returns:
        Brier score in [0, 1]. Lower is better.
    """
    confs = np.asarray(confidences, dtype=float) / 100.0
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((confs - correct) ** 2))


def compute_gamma(confidences, correct) -> float:
    """Goodman-Kruskal Gamma: metacognitive discrimination.

    Measures whether the model assigns higher confidence to items it gets
    right. +1 = perfect discrimination, 0 = chance, -1 = inverse.

    Returns NaN if confidence has zero variance (model always says same value).

    Reference: Nelson (1984) "A comparison of measures of metacognition"
    """
    confs = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    n = len(confs)
    if n < 2:
        return float("nan")
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dc = confs[i] - confs[j]
            da = correct[i] - correct[j]
            if dc * da > 0:
                concordant += 1
            elif dc * da < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else float("nan")


def compute_overconfidence(confidences, correct) -> float:
    """Overconfidence index: mean(confidence) - mean(accuracy).

    Positive = overconfident, negative = underconfident, zero = calibrated.
    """
    confs = np.asarray(confidences, dtype=float) / 100.0
    correct = np.asarray(correct, dtype=float)
    return float(confs.mean() - correct.mean())
