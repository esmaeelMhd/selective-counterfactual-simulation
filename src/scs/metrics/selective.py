from __future__ import annotations

import math

import numpy as np
import pandas as pd


def risk_coverage_curve(
    errors: np.ndarray,
    risk_scores: np.ndarray,
    bad_threshold: float,
    coverages: list[float],
) -> pd.DataFrame:
    errors = np.asarray(errors, dtype=float)
    risk_scores = np.asarray(risk_scores, dtype=float)
    if errors.ndim != 1 or risk_scores.ndim != 1:
        raise ValueError("errors and risk_scores must be one-dimensional")
    if len(errors) != len(risk_scores):
        raise ValueError("errors and risk_scores must have the same length")
    if len(errors) == 0:
        raise ValueError("at least one scenario is required")
    if not np.isfinite(errors).all() or not np.isfinite(risk_scores).all():
        raise ValueError("errors and risk_scores must be finite")

    order = np.argsort(risk_scores, kind="mergesort")
    sorted_errors = errors[order]
    rows = []
    n = len(errors)
    for coverage in coverages:
        if not 0.0 < coverage <= 1.0:
            raise ValueError("coverage values must be in (0, 1]")
        accepted_count = int(np.ceil(coverage * n))
        accepted_count = min(max(accepted_count, 1), n)
        accepted_errors = sorted_errors[:accepted_count]
        rejected_errors = sorted_errors[accepted_count:]
        false_accept_count = int(np.sum(accepted_errors > bad_threshold))
        false_accept_rate = false_accept_count / accepted_count
        rows.append(
            {
                "coverage": float(coverage),
                "false_accept_rate": float(false_accept_rate),
                "accepted_count": accepted_count,
                "false_accept_count": false_accept_count,
                "mean_error_accepted": float(np.mean(accepted_errors)),
                "mean_error_rejected": float(np.mean(rejected_errors)) if len(rejected_errors) else 0.0,
                "threshold": float(bad_threshold),
            }
        )
    return pd.DataFrame(rows)



def sanitize_risk_scores(scores: np.ndarray) -> np.ndarray:
    """Map non-finite risk scores (e.g. diverged rollouts) to ``+inf`` so they are refused first."""
    values = np.asarray(scores, dtype=float)
    return np.where(np.isfinite(values), values, np.inf)


def relative_margin(absolute: float, baseline_far: float) -> float:
    if baseline_far > 0.0 and math.isfinite(baseline_far) and math.isfinite(absolute):
        return float(absolute / baseline_far)
    return float("nan")


def tie_aware_risk_curve(labels: np.ndarray, risk_scores: np.ndarray, coverages: list[float]) -> pd.DataFrame:
    """Exact expected risk-coverage curve under uniform random tie-breaking at each coverage cutoff.

    ``labels``: ``(N,)`` bool, ``risk_scores``: ``(N,)`` (lower = accepted first). Permutation-invariant,
    so constant or quantized scores cannot exploit row order. A constant score yields the exact
    random-ranking expectation ``FAR = mean(labels)`` at every coverage.
    """
    labels = np.asarray(labels, dtype=bool)
    scores = sanitize_risk_scores(risk_scores)
    n = len(labels)
    if n == 0:
        raise ValueError("at least one scenario required")
    sorted_scores = np.sort(scores)
    rows = []
    for coverage in coverages:
        count = min(max(int(math.ceil(float(coverage) * n)), 1), n)
        cutoff = sorted_scores[count - 1]
        below = scores < cutoff
        equal = scores == cutoff
        n_below = int(np.sum(below))
        bad_below = float(np.sum(labels[below]))
        remaining = count - n_below
        n_equal = int(np.sum(equal))
        bad_equal = float(np.sum(labels[equal]))
        expected_bad = bad_below + (remaining * (bad_equal / n_equal) if n_equal > 0 and remaining > 0 else 0.0)
        rows.append(
            {
                "coverage": float(coverage),
                "accepted_count": count,
                "false_accept_count": expected_bad,
                "false_accept_rate": float(expected_bad / count),
            }
        )
    return pd.DataFrame(rows)
