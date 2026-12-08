"""Markovian Pre-LayerNorm Residual MLP world model (PyTorch, non-recurrent).

Math and tensor shapes:
- ``states``: ``(B, T + 1, Ds)``, ``actions``: ``(B, T, Da)``, ``disturbances``: ``(B, T, Dd)``
- One-step residual delta map:
  ``x_{t+1} = x_t + y_mean + y_std * f_theta([u_tilde_t, d_tilde_t, x_tilde_t])``
  where ``f_theta`` is a Pre-LayerNorm SiLU Residual MLP with zero-initialized block readouts.
- Trained on standardized one-step transitions with Gaussian state-input noise
  (``state_noise_std``) to contract small compounding rollout perturbations, using
  time-blocked validation free-running rollout RMSE for early stopping (same budget
  as ``LSTMWorldModel``). Strictly Markovian (zero recurrent hidden state).
"""

from __future__ import annotations

import math

import numpy as np

from scs.models.base import (
    EarlyStopping,
    build_lag_windows,
    subset_batch,
    time_blocked_split,
    validate_history,
    validate_rollout_batch,
    validate_rollout_inputs,
    validation_rmse,
)
from scs.systems.base import TrajectoryBatch

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if nn is not None:

    class _ResidualBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(dim, dim)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(self.act(self.fc1(self.norm(x))))

    class _ResMLPNet(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128, num_blocks: int = 2) -> None:
            super().__init__()
            self.in_proj = nn.Linear(in_dim, hidden_dim)
            self.blocks = nn.ModuleList([_ResidualBlock(hidden_dim) for _ in range(num_blocks)])
            self.out_norm = nn.LayerNorm(hidden_dim)
            self.out_proj = nn.Linear(hidden_dim, out_dim)
            nn.init.normal_(self.out_proj.weight, std=1e-3)
            nn.init.zeros_(self.out_proj.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            for block in self.blocks:
                h = block(h)
            return self.out_proj(self.out_norm(h))


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("ResMLP world model needs torch")
    return torch, nn


class ResMLPWorldModel:
    model_id = "res_mlp_world"

    def __init__(
        self,
        random_state: int = 0,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        epochs: int = 120,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        state_noise_std: float = 0.05,
        early_stopping: bool = False,
        validation_fraction: float = 0.15,
        validation_gap: int = 0,
        check_every: int = 5,
        patience: int = 3,
        projection_factory=None,
        use_history: bool = False,
        lag_steps: int = 1,
    ) -> None:
        if epochs < 1 or batch_size < 1 or check_every < 1 or hidden_dim < 1 or num_blocks < 1 or lag_steps < 1:
            raise ValueError("epochs, batch_size, check_every, hidden_dim, num_blocks, and lag_steps must be positive")
        if state_noise_std < 0.0:
            raise ValueError("state_noise_std must be nonnegative")
        self.random_state = int(random_state)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.state_noise_std = float(state_noise_std)
        self.early_stopping = bool(early_stopping)
        self.validation_fraction = float(validation_fraction)
        self.validation_gap = int(validation_gap)
        self.check_every = int(check_every)
        self.patience = int(patience)
        self.projection_factory = projection_factory
        self.use_history = bool(use_history)
        self.lag_steps = int(lag_steps) if self.use_history else 1

        self.selected_epochs: int | None = None
        self.validation_curve: list[tuple[int, float]] = []
        self.train_losses: list[float] = []
        self.net = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.residual_std: np.ndarray | None = None

    def fit(self, train: TrajectoryBatch) -> None:
        torch_mod, _ = _require_torch()
        torch_mod.manual_seed(self.random_state)
        validation = None
        stopper = None
        if self.early_stopping:
            fit_rows, validation_rows = time_blocked_split(
                train.n_trajectories, self.validation_fraction, self.validation_gap
            )
            validation = subset_batch(train, validation_rows)
            train = subset_batch(train, fit_rows)
            stopper = EarlyStopping(self.patience)

        states = np.asarray(train.states, dtype=float)
        actions = np.asarray(train.actions, dtype=float)
        disturbances = np.asarray(train.disturbances, dtype=float)
        step_features = np.concatenate([actions, disturbances, states[:, :-1, :]], axis=-1)
        deltas = states[:, 1:, :] - states[:, :-1, :]

        state_dim = int(states.shape[-1])
        step_dim = int(step_features.shape[-1])
        u_dim = step_dim - state_dim

        if self.use_history and self.lag_steps > 1:
            if train.measured_history is None:
                raise ValueError("ResMLPWorldModel with use_history=True requires measured_history")
            hist = np.asarray(train.measured_history, dtype=float)
            combined_x = np.concatenate([hist, step_features], axis=1)
            self.x_mean = combined_x.mean(axis=(0, 1))
            self.x_std = np.maximum(combined_x.std(axis=(0, 1)), 1e-6)
            step_scaled = (step_features - self.x_mean) / self.x_std
            hist_scaled = (hist - self.x_mean) / self.x_std
            windowed = build_lag_windows(step_scaled, hist_scaled, self.lag_steps)
            in_dim = int(windowed.shape[-1])
            x_flat = windowed.reshape(-1, in_dim).astype(np.float32)
        else:
            self.x_mean = step_features.mean(axis=(0, 1))
            self.x_std = np.maximum(step_features.std(axis=(0, 1)), 1e-6)
            in_dim = step_dim
            x_flat = ((step_features - self.x_mean) / self.x_std).reshape(-1, in_dim).astype(np.float32)

        self.y_mean = deltas.mean(axis=(0, 1))
        self.y_std = np.maximum(deltas.std(axis=(0, 1)), 1e-6)
        y_flat = ((deltas - self.y_mean) / self.y_std).reshape(-1, state_dim).astype(np.float32)
        x_tensor = torch_mod.tensor(x_flat)
        y_tensor = torch_mod.tensor(y_flat)
        n_transitions = int(x_tensor.shape[0])

        # Mask of state columns inside the flattened lag window so noise only perturbs states.
        state_col_mask = np.zeros(in_dim, dtype=np.float32)
        for slot in range(self.lag_steps):
            state_col_mask[slot * step_dim + u_dim : (slot + 1) * step_dim] = 1.0
        state_mask_t = torch_mod.tensor(state_col_mask)

        net = _ResMLPNet(in_dim, state_dim, hidden_dim=self.hidden_dim, num_blocks=self.num_blocks)
        optimizer = torch_mod.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        generator = torch_mod.Generator().manual_seed(self.random_state)

        self.net = net
        self.train_losses = []
        net.train()
        for epoch in range(self.epochs):
            perm = torch_mod.randperm(n_transitions, generator=generator)
            total = 0.0
            weight = 0
            for start in range(0, n_transitions, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = x_tensor[idx]
                if self.state_noise_std > 0.0:
                    noise = torch_mod.randn(xb.shape, generator=generator) * (self.state_noise_std * state_mask_t)
                    xb = xb + noise
                optimizer.zero_grad()
                pred = net(xb)
                loss = torch_mod.mean((pred - y_tensor[idx]) ** 2)
                loss.backward()
                torch_mod.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                count = int(idx.shape[0])
                total += float(loss.detach()) * count
                weight += count
            self.train_losses.append(total / max(weight, 1))
            if validation is not None and ((epoch + 1) % self.check_every == 0 or epoch + 1 == self.epochs):
                score = validation_rmse(self, validation, self.projection_factory)
                net.train()
                snapshot = lambda: {key: value.clone() for key, value in net.state_dict().items()}
                if stopper.update(epoch + 1, score if math.isfinite(score) else float("inf"), snapshot):
                    break

        if validation is not None:
            if stopper.best_state is None:
                raise RuntimeError("validation score never improved; the rollout may have diverged")
            net.load_state_dict(stopper.best_state)
            self.selected_epochs = stopper.best_epoch
            self.validation_curve = stopper.curve
        else:
            self.selected_epochs = self.epochs

        net.eval()
        with torch_mod.no_grad():
            predicted = net(x_tensor).numpy()
        restored = predicted * self.y_std + self.y_mean
        residual = deltas.reshape(-1, state_dim) - restored
        self.residual_std = np.maximum(np.std(residual, axis=0), 1e-5)
        self.net = net

    def predict_rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
    ) -> np.ndarray:
        hist_b = None if history is None else np.asarray(history, dtype=float)[None, :, :]
        rolled = self.predict_rollouts(
            initial_state[None, :], actions[None, :, :], disturbances[None, :, :], history=hist_b
        )
        return rolled[0]

    def predict_rollouts(
        self,
        initial_states: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
        noise: np.ndarray | None = None,
        project=None,
    ) -> np.ndarray:
        torch_mod, _ = _require_torch()
        if self.net is None or self.x_mean is None or self.x_std is None or self.y_mean is None or self.y_std is None:
            raise RuntimeError("model must be fit before rollout")
        initial_states, actions, disturbances = validate_rollout_batch(initial_states, actions, disturbances)
        validate_history(history, initial_states.shape[0])
        self.net.eval()

        batch, horizon, action_dim = actions.shape
        disturbance_dim = disturbances.shape[-1]
        state_dim = initial_states.shape[1]
        if noise is not None and noise.shape != (batch, horizon, state_dim):
            raise ValueError("noise must have shape (batch, horizon, state_dim)")

        u_dim = action_dim + disturbance_dim
        u_raw = np.concatenate([actions, disturbances], axis=-1)
        u_scaled = torch_mod.tensor(((u_raw - self.x_mean[:u_dim]) / self.x_std[:u_dim]).astype(np.float32))
        s_mean = self.x_mean[u_dim:]
        s_std = self.x_std[u_dim:]

        states = np.empty((batch, horizon + 1, state_dim), dtype=float)
        states[:, 0, :] = initial_states
        cur = initial_states
        step_dim = u_dim + state_dim
        buf = None
        if self.use_history and self.lag_steps > 1:
            if history is None:
                raise ValueError("ResMLPWorldModel with use_history=True requires history")
            hist = np.asarray(history, dtype=float)
            if hist.shape[1] < self.lag_steps - 1 or hist.shape[2] != step_dim:
                raise ValueError(
                    f"history must have shape ({batch}, >={self.lag_steps - 1}, {step_dim}), got {hist.shape}"
                )
            hist_scaled = ((hist[:, -(self.lag_steps - 1) :, :] - self.x_mean) / self.x_std).astype(np.float32)
            buf = torch_mod.empty((batch, self.lag_steps, step_dim), dtype=torch_mod.float32)
            buf[:, :-1, :] = torch_mod.tensor(hist_scaled)
        with torch_mod.no_grad():
            for time in range(horizon):
                s_scaled = torch_mod.tensor(((cur - s_mean) / s_std).astype(np.float32))
                step_x = torch_mod.cat([u_scaled[:, time, :], s_scaled], dim=-1)
                if buf is not None:
                    buf[:, -1, :] = step_x
                    xb = buf.reshape(batch, self.lag_steps * step_dim)
                else:
                    xb = step_x
                delta = self.net(xb).numpy().astype(float) * self.y_std + self.y_mean
                raw = cur + delta
                if noise is not None:
                    raw = raw + noise[:, time]
                if project is not None:
                    raw = np.asarray(project(time, raw), dtype=float)
                states[:, time + 1, :] = raw
                cur = raw
                if buf is not None:
                    buf[:, :-1, :] = buf[:, 1:, :].clone()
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
        initial_state, actions, disturbances = validate_rollout_inputs(initial_state, actions, disturbances)
        mean = self.predict_rollout(initial_state, actions, disturbances)
        rng = np.random.default_rng(self.random_state + 1997)
        noise = rng.normal(0.0, self.residual_std, size=(n_samples, len(actions), mean.shape[-1]))
        samples = np.repeat(mean[None, :, :], n_samples, axis=0)
        samples[:, 1:, :] = samples[:, 1:, :] + np.cumsum(noise, axis=1)
        return samples
