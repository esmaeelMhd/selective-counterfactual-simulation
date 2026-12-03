from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from scs.models.base import RolloutArtifacts
from scs.systems.base import TrajectoryBatch


@dataclass(frozen=True)
class JudgeContext:
    """Inputs passed to Tier-1 unsupervised refusal signal judges."""

    batch: TrajectoryBatch
    artifacts: RolloutArtifacts
    encoded_latents: np.ndarray | None = None
    state_scale: tuple[np.ndarray, np.ndarray] | None = None


@runtime_checkable
class SignalJudge(Protocol):
    """Tier-1 unsupervised refusal signal scorer (higher = riskier)."""

    judge_id: str

    def fit(self, train_ctx: JudgeContext, cal_ctx: JudgeContext) -> None:
        """Fit reference statistics using training and/or calibration contexts only."""

    def score(self, eval_ctx: JudgeContext) -> np.ndarray:
        """Return per-scenario risk scores of shape ``(n,)``; NaN if unavailable."""


@runtime_checkable
class MetaRefusalJudge(Protocol):
    """Tier-2 supervised calibration ranker or multi-signal guard."""

    judge_id: str

    def fit(
        self,
        cal_signals: pd.DataFrame,
        cal_bad_labels: np.ndarray,
        selection_coverages: tuple[float, ...],
    ) -> None:
        """Fit on finite Tier-1 calibration signals and target labels only."""

    def score(self, eval_signals: pd.DataFrame) -> np.ndarray:
        """Return per-scenario risk scores of shape ``(n,)``; non-finite inputs map to +inf."""
