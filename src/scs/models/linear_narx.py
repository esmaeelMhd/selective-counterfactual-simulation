from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from scs.models.base import (
    build_lag_windows,
    flatten_supervised,
    rollout_from_delta,
    validate_history,
    validate_rollout_batch,
    validate_rollout_inputs,
)
from scs.systems.base import TrajectoryBatch


class LinearNARXModel:
    model_id = "linear_narx"

    def __init__(
        self,
        alpha: float = 1e-3,
        random_state: int = 0,
        use_history: bool = False,
        lag_steps: int = 1,
    ) -> None:
        self.alpha = alpha
        self.random_state = random_state
        self.use_history = bool(use_history)
        self.lag_steps = int(lag_steps)
        if self.lag_steps < 1:
            raise ValueError("lag_steps must be positive")
        self.regressor = Ridge(alpha=alpha)
        self.residual_std: np.ndarray | None = None
        self.state_dim: int | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None

    def fit(self, train: TrajectoryBatch) -> None:
        if self.use_history and self.lag_steps > 1:
            if train.measured_history is None:
                raise ValueError("LinearNARXModel with use_history=True requires measured_history")
            step_feats = np.concatenate([train.actions, train.disturbances, train.states[:, :-1, :]], axis=-1)
            windows = build_lag_windows(step_feats, train.measured_history, self.lag_steps)
            features = windows.reshape(-1, windows.shape[-1])
            targets = (train.states[:, 1:, :] - train.states[:, :-1, :]).reshape(-1, train.states.shape[-1])
            self.x_mean = features.mean(axis=0)
            self.x_std = np.maximum(features.std(axis=0), 1e-6)
            scaled = (features - self.x_mean) / self.x_std
            self.regressor.fit(scaled, targets)
            residuals = targets - self.regressor.predict(scaled)
        else:
            features, targets = flatten_supervised(train)
            self.regressor.fit(features, targets)
            residuals = targets - self.regressor.predict(features)
        self.residual_std = np.maximum(np.std(residuals, axis=0), 1e-5)
        self.state_dim = int(targets.shape[-1])

    def _predict_delta(self, state: np.ndarray, action: np.ndarray, disturbance: np.ndarray) -> np.ndarray:
        feature = np.concatenate([state, action, disturbance], axis=0)[None, :]
        return np.asarray(self.regressor.predict(feature), dtype=float).reshape(-1)

    def _delta_batch(self, states: np.ndarray, actions: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
        features = np.concatenate([states, actions, disturbances], axis=1)
        return np.asarray(self.regressor.predict(features), dtype=float).reshape(len(features), -1)

    def predict_rollouts(
        self,
        initial_states: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
        noise: np.ndarray | None = None,
        project=None,
    ) -> np.ndarray:
        initial_states, actions, disturbances = validate_rollout_batch(initial_states, actions, disturbances)
        validate_history(history, initial_states.shape[0])
        if self.use_history and self.lag_steps > 1:
            if history is None or self.x_mean is None or self.x_std is None:
                raise RuntimeError("history-conditioned LinearNARXModel requires history and prior fit")
            batch, horizon, action_dim = actions.shape
            dist_dim = disturbances.shape[-1]
            state_dim = initial_states.shape[1]
            f_dim = action_dim + dist_dim + state_dim
            hist = np.asarray(history, dtype=float)
            if hist.shape[1] < self.lag_steps - 1 or hist.shape[2] != f_dim:
                raise ValueError(f"history must have shape ({batch}, >={self.lag_steps - 1}, {f_dim}), got {hist.shape}")
            buf = np.empty((batch, self.lag_steps, f_dim), dtype=float)
            buf[:, :-1, :] = hist[:, -(self.lag_steps - 1) :, :]
            states = np.empty((batch, horizon + 1, state_dim), dtype=float)
            states[:, 0, :] = initial_states
            for t in range(horizon):
                buf[:, -1, :] = np.concatenate([actions[:, t, :], disturbances[:, t, :], states[:, t, :]], axis=-1)
                feat = (buf.reshape(batch, self.lag_steps * f_dim) - self.x_mean) / self.x_std
                delta = np.asarray(self.regressor.predict(feat), dtype=float).reshape(batch, state_dim)
                nxt = states[:, t, :] + delta
                if noise is not None:
                    nxt = nxt + noise[:, t]
                if project is not None:
                    nxt = np.asarray(project(t, nxt), dtype=float)
                states[:, t + 1, :] = nxt
                buf[:, :-1, :] = buf[:, 1:, :]
            return states
        return rollout_from_delta(self._delta_batch, initial_states, actions, disturbances, noise, project)

    def predict_rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
    ) -> np.ndarray:
        initial_state, actions, disturbances = validate_rollout_inputs(initial_state, actions, disturbances)
        if self.use_history and self.lag_steps > 1:
            hist_b = None if history is None else np.asarray(history, dtype=float)[None, :, :]
            return self.predict_rollouts(initial_state[None, :], actions[None, :, :], disturbances[None, :, :], history=hist_b)[0]
        states = np.empty((len(actions) + 1, initial_state.shape[0]), dtype=float)
        states[0] = initial_state
        for t in range(len(actions)):
            states[t + 1] = states[t] + self._predict_delta(states[t], actions[t], disturbances[t])
        return states

    def predict_rollout_samples(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        if self.residual_std is None:
            raise RuntimeError("model must be fit before sampling")
        rng = np.random.default_rng(self.random_state + 991)
        samples = np.empty((n_samples, len(actions) + 1, initial_state.shape[0]), dtype=float)
        for sample_idx in range(n_samples):
            states = np.empty((len(actions) + 1, initial_state.shape[0]), dtype=float)
            states[0] = initial_state
            for t in range(len(actions)):
                noise = rng.normal(0.0, self.residual_std)
                states[t + 1] = states[t] + self._predict_delta(states[t], actions[t], disturbances[t]) + noise
            samples[sample_idx] = states
        return samples

