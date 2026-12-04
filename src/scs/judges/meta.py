from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def sanitize_risk_scores(scores: np.ndarray) -> np.ndarray:
    """Replace non-finite risk scores with ``+inf`` so they are refused first."""
    values = np.asarray(scores, dtype=float)
    return np.where(np.isfinite(values), values, np.inf)


def tie_aware_risk_curve(
    labels: np.ndarray,
    risk_scores: np.ndarray,
    coverages: Sequence[float],
) -> pd.DataFrame:
    """Permutation-invariant expected FAR under uniform random tie-breaking."""
    labels_arr = np.asarray(labels, dtype=bool)
    scores = sanitize_risk_scores(risk_scores)
    n = len(labels_arr)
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
        bad_below = float(np.sum(labels_arr[below]))
        remaining = count - n_below
        n_equal = int(np.sum(equal))
        bad_equal = float(np.sum(labels_arr[equal]))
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


def tie_aware_low_coverage_far(
    labels: np.ndarray,
    risk_scores: np.ndarray,
    coverages: Sequence[float],
) -> float:
    return float(tie_aware_risk_curve(labels, risk_scores, coverages)["false_accept_rate"].mean())


def _calibration_auc(labels: np.ndarray, score: np.ndarray) -> float:
    labels_arr = np.asarray(labels, dtype=bool)
    if labels_arr.sum() == 0 or labels_arr.sum() == len(labels_arr):
        return 0.5
    return float(roc_auc_score(labels_arr.astype(int), sanitize_risk_scores(score)))


class CalibrationSelectedRanker:
    """Tier-2 meta-judge selecting among ``best_signal``, ``rank_mean``, ``natural_sum``, and ``logistic``.

    Fits strictly on finite calibration signal columns and target labels. Any non-finite test
    signal value is mapped to ``+inf`` (maximum risk).
    """

    def __init__(self, judge_id: str = "calibration_selected_ranker") -> None:
        self.judge_id = str(judge_id)
        self.selected_candidate_: str | None = None
        self.selected_columns_: list[str] = []
        self.best_column_: str | None = None
        self.degenerate_calibration_: bool = False
        self.orientations_: dict[str, int] = {}
        self.rank_refs_: dict[str, np.ndarray] = {}
        self.natural_stats_: dict[str, tuple[float, float]] = {}
        self.logistic_ = None

    def _orient(self, values: np.ndarray, orientation: int) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        return np.where(np.isfinite(arr), orientation * arr, np.inf)

    def _score_rank_mean(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for col in self.selected_columns_:
            ref = self.rank_refs_[col]
            raw = df[col].to_numpy(dtype=float)
            ranks = np.full(len(raw), np.inf, dtype=float)
            finite = np.isfinite(raw)
            if finite.any():
                ranks[finite] = np.searchsorted(ref, self.orientations_[col] * raw[finite], side="right") / max(
                    len(ref), 1
                )
            parts.append(ranks)
        return np.mean(np.vstack(parts), axis=0)

    def _score_natural_sum(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for col in self.selected_columns_:
            mean, std = self.natural_stats_[col]
            raw = df[col].to_numpy(dtype=float)
            z = np.full(len(raw), np.inf, dtype=float)
            finite = np.isfinite(raw)
            if finite.any():
                z[finite] = ((self.orientations_[col] * raw[finite]) - mean) / std
            parts.append(z)
        return np.sum(np.vstack(parts), axis=0)

    def _score_logistic(self, df: pd.DataFrame) -> np.ndarray:
        if self.logistic_ is None:
            return self._score_rank_mean(df)
        arr = df[self.selected_columns_].to_numpy(dtype=float)
        out = np.full(len(df), np.inf, dtype=float)
        finite_rows = np.isfinite(arr).all(axis=1)
        if finite_rows.any():
            out[finite_rows] = self.logistic_.predict_proba(df.loc[finite_rows, self.selected_columns_])[:, 1]
        return out

    def fit(
        self,
        cal_signals: pd.DataFrame,
        cal_bad_labels: np.ndarray,
        selection_coverages: tuple[float, ...],
    ) -> None:
        labels = np.asarray(cal_bad_labels, dtype=bool)
        if len(cal_signals) != len(labels) or len(labels) == 0:
            raise ValueError("cal_signals and cal_bad_labels must have matching non-zero length")
        available = [
            col
            for col in cal_signals.columns
            if np.isfinite(cal_signals[col].to_numpy(dtype=float)).all()
        ]
        if not available:
            raise RuntimeError("no finite refusal signal available on calibration rows")
        self.selected_columns_ = list(available)
        self.degenerate_calibration_ = bool(labels.sum() == 0 or labels.sum() == len(labels))
        self.orientations_ = {}
        self.rank_refs_ = {}
        self.natural_stats_ = {}
        for col in available:
            vals = cal_signals[col].to_numpy(dtype=float)
            if self.degenerate_calibration_:
                orientation = 1
            else:
                orientation = 1 if float(vals[labels].mean()) >= float(vals[~labels].mean()) else -1
            self.orientations_[col] = orientation
            oriented = orientation * vals
            self.rank_refs_[col] = np.sort(oriented)
            self.natural_stats_[col] = (float(np.mean(oriented)), max(float(np.std(oriented)), 1e-6))

        if self.degenerate_calibration_:
            # No supervised target variation on calibration: fall back to symmetric unsupervised
            # rank aggregation instead of breaking exact ties alphabetically.
            self.best_column_ = available[0]
            self.logistic_ = None
            self.selected_candidate_ = "rank_mean"
            return

        single_candidates = []
        for col in available:
            cal_score = self._orient(cal_signals[col].to_numpy(dtype=float), self.orientations_[col])
            single_candidates.append(
                (
                    tie_aware_low_coverage_far(labels, cal_score, selection_coverages),
                    -_calibration_auc(labels, cal_score),
                    col,
                )
            )
        self.best_column_ = sorted(single_candidates)[0][2]

        if 0 < int(labels.sum()) < len(labels):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
            pipe.fit(cal_signals[available], labels.astype(int))
            self.logistic_ = pipe
        else:
            self.logistic_ = None

        cal_candidates = {
            "best_signal": self._orient(
                cal_signals[self.best_column_].to_numpy(dtype=float), self.orientations_[self.best_column_]
            ),
            "rank_mean": self._score_rank_mean(cal_signals),
            "natural_sum": self._score_natural_sum(cal_signals),
            "logistic": self._score_logistic(cal_signals),
        }
        self.selected_candidate_ = min(
            cal_candidates,
            key=lambda name: (
                tie_aware_low_coverage_far(labels, cal_candidates[name], selection_coverages),
                -_calibration_auc(labels, cal_candidates[name]),
                name,
            ),
        )

    def score(self, eval_signals: pd.DataFrame) -> np.ndarray:
        if self.selected_candidate_ is None or self.best_column_ is None:
            raise RuntimeError("CalibrationSelectedRanker must be fit before scoring")
        if self.selected_candidate_ == "best_signal":
            return self._orient(
                eval_signals[self.best_column_].to_numpy(dtype=float), self.orientations_[self.best_column_]
            )
        if self.selected_candidate_ == "rank_mean":
            return self._score_rank_mean(eval_signals)
        if self.selected_candidate_ == "natural_sum":
            return self._score_natural_sum(eval_signals)
        if self.selected_candidate_ == "logistic":
            return self._score_logistic(eval_signals)
        raise RuntimeError(f"unknown selected candidate: {self.selected_candidate_}")
