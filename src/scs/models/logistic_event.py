from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scs.models.base import RolloutArtifacts, validate_rollout_batch
from scs.systems.base import TrajectoryBatch


class LogisticEventBaseline:
    """Probabilistic linear baseline predicting trajectory event probabilities from ``(s_0, a)``."""

    model_id = "logistic_event_baseline"

    def __init__(self, random_state: int = 0, c_reg: float = 1.0) -> None:
        self.random_state = int(random_state)
        self.c_reg = float(c_reg)
        self.models_: list[object] = []
        self.constant_probs_: list[float | None] = []
        self.n_events_: int = 0

    @staticmethod
    def _features(initial_states: np.ndarray, actions: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
        s0 = np.asarray(initial_states, dtype=float)
        act = np.asarray(actions, dtype=float)
        parts = [s0, np.mean(act, axis=1), np.std(act, axis=1)]
        if disturbances.shape[-1] > 0:
            dist = np.asarray(disturbances, dtype=float)
            parts.extend([np.mean(dist, axis=1), np.std(dist, axis=1)])
        return np.concatenate(parts, axis=-1)

    def fit(self, train: TrajectoryBatch) -> None:
        if train.event_labels is None:
            raise ValueError("LogisticEventBaseline requires train.event_labels")
        x = self._features(train.states[:, 0, :], train.actions, train.disturbances)
        y = np.asarray(train.event_labels, dtype=int)
        self.n_events_ = int(y.shape[1])
        self.models_ = []
        self.constant_probs_ = []
        for idx in range(self.n_events_):
            col = y[:, idx]
            if int(col.sum()) == 0 or int(col.sum()) == len(col):
                self.models_.append(None)
                self.constant_probs_.append(float(np.mean(col)))
            else:
                clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=self.c_reg, max_iter=300, random_state=self.random_state),
                )
                clf.fit(x, col)
                self.models_.append(clf)
                self.constant_probs_.append(None)

    def predict_rollout_artifacts(
        self,
        initial_states: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
        n_samples: int = 0,
        project=None,
        evaluate_events=None,
    ) -> RolloutArtifacts:
        del history, n_samples, project, evaluate_events
        if self.n_events_ == 0:
            raise RuntimeError("LogisticEventBaseline must be fit before prediction")
        initial_states, actions, disturbances = validate_rollout_batch(initial_states, actions, disturbances)
        x = self._features(initial_states, actions, disturbances)
        probs = np.empty((len(x), self.n_events_), dtype=float)
        for idx in range(self.n_events_):
            clf = self.models_[idx]
            if clf is None:
                probs[:, idx] = float(self.constant_probs_[idx] or 0.0)
            else:
                probs[:, idx] = clf.predict_proba(x)[:, 1]
        return RolloutArtifacts(
            states=None,
            event_probs=probs,
            event_preds=(probs >= 0.5).astype(bool),
        )
