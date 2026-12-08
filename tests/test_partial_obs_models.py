"""Partial observability & history-conditioning invariants for LinearNARX, LSTM, and ResMLP."""

from __future__ import annotations

import numpy as np
import pytest

from scs.models.base import build_lag_windows
from scs.models.linear_narx import LinearNARXModel
from scs.systems.base import TrajectoryBatch


def _partially_observed_oscillator(n: int = 40, history_len: int = 8, horizon: int = 12, seed: int = 0) -> TrajectoryBatch:
    """Damped spring-mass system where only position q_t is observed (velocity v_t is hidden)."""
    rng = np.random.default_rng(seed)
    total = history_len + horizon
    dt = 0.15
    q = np.zeros((n, total + 1), dtype=float)
    v = np.zeros((n, total + 1), dtype=float)
    u = rng.normal(0.0, 0.5, size=(n, total, 1))
    d = np.zeros((n, total, 1), dtype=float)
    q[:, 0] = rng.normal(0.0, 1.0, size=n)
    v[:, 0] = rng.normal(0.0, 1.5, size=n)
    for t in range(total):
        a = -1.2 * q[:, t] - 0.3 * v[:, t] + u[:, t, 0]
        v[:, t + 1] = v[:, t] + dt * a
        q[:, t + 1] = q[:, t] + dt * v[:, t + 1]

    obs = q[:, :, None]  # (n, total + 1, 1)
    hist_steps = np.concatenate([u[:, :history_len, :], d[:, :history_len, :], obs[:, :history_len, :]], axis=-1)
    return TrajectoryBatch(
        states=obs[:, history_len:, :],
        actions=u[:, history_len:, :],
        disturbances=d[:, history_len:, :],
        scenario_type=["oscillator"] * n,
        split="model_train",
        system_id="oscillator",
        measured_history=hist_steps,
    )


def test_build_lag_windows_matches_manual_causal_slice() -> None:
    hist = np.arange(2 * 4 * 3, dtype=float).reshape(2, 4, 3)
    steps = (100.0 + np.arange(2 * 5 * 3, dtype=float)).reshape(2, 5, 3)
    win = build_lag_windows(steps, hist, lag_steps=3)
    assert win.shape == (2, 5, 9)
    # At t=0: [hist[-2], hist[-1], steps[0]]
    np.testing.assert_allclose(win[0, 0], np.concatenate([hist[0, 2], hist[0, 3], steps[0, 0]]))
    # At t=2: [steps[0], steps[1], steps[2]]
    np.testing.assert_allclose(win[1, 2], np.concatenate([steps[1, 0], steps[1, 1], steps[1, 2]]))


def test_history_conditioned_models_infer_hidden_velocity_and_beat_memoryless() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timesim")
    from scs.models.lstm_world import LSTMWorldModel
    from scs.models.res_mlp_world import ResMLPWorldModel

    train = _partially_observed_oscillator(n=60, history_len=8, horizon=12, seed=0)
    test = _partially_observed_oscillator(n=24, history_len=8, horizon=12, seed=1)

    # 1. Multi-lag LinearNARX strictly beats 1-step LinearNARX when velocity is hidden.
    narx_no_h = LinearNARXModel(alpha=1e-4, use_history=False)
    narx_h = LinearNARXModel(alpha=1e-4, use_history=True, lag_steps=4)
    narx_no_h.fit(train)
    narx_h.fit(train)
    p_no_h = narx_no_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=test.measured_history)
    p_h = narx_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=test.measured_history)
    assert np.sqrt(np.mean((p_h - test.states) ** 2)) < 0.25 * np.sqrt(np.mean((p_no_h - test.states) ** 2))

    # 2. History-warmed LSTM beats zero-init LSTM and responds to history changes.
    lstm_no_h = LSTMWorldModel(random_state=0, hidden_dim=24, num_layers=1, epochs=35, learning_rate=5e-3, use_history=False)
    lstm_h = LSTMWorldModel(random_state=0, hidden_dim=24, num_layers=1, epochs=35, learning_rate=5e-3, use_history=True)
    lstm_no_h.fit(train)
    lstm_h.fit(train)
    pl_no_h = lstm_no_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=test.measured_history)
    pl_h = lstm_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=test.measured_history)
    assert np.sqrt(np.mean((pl_h - test.states) ** 2)) < 0.5 * np.sqrt(np.mean((pl_no_h - test.states) ** 2))
    pl_flipped = lstm_h.predict_rollouts(
        test.states[:, 0], test.actions, test.disturbances, history=-test.measured_history
    )
    assert not np.allclose(pl_h, pl_flipped)

    # 3. Delay-embedded ResMLP beats memoryless ResMLP and fails loudly if history is omitted.
    mlp_no_h = ResMLPWorldModel(
        random_state=0, hidden_dim=32, num_blocks=2, epochs=35, learning_rate=5e-3, state_noise_std=0.0, use_history=False
    )
    mlp_h = ResMLPWorldModel(
        random_state=0,
        hidden_dim=32,
        num_blocks=2,
        epochs=35,
        learning_rate=5e-3,
        state_noise_std=0.0,
        use_history=True,
        lag_steps=4,
    )
    mlp_no_h.fit(train)
    mlp_h.fit(train)
    pm_no_h = mlp_no_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=test.measured_history)
    pm_h = mlp_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=test.measured_history)
    assert np.sqrt(np.mean((pm_h - test.states) ** 2)) < 0.35 * np.sqrt(np.mean((pm_no_h - test.states) ** 2))
    with pytest.raises(ValueError, match="history"):
        mlp_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=None)
    with pytest.raises(ValueError, match="history"):
        lstm_h.predict_rollouts(test.states[:, 0], test.actions, test.disturbances, history=None)
