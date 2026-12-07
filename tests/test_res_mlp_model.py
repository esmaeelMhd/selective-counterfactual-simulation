"""Math, Markovian-invariance, early-stopping, and determinism tests for ResMLP world models."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from scs.systems.base import TrajectoryBatch


def _linear_batch() -> TrajectoryBatch:
    rng = np.random.default_rng(0)
    n, horizon, state_dim = 12, 6, 2
    actions = rng.normal(size=(n, horizon, 1))
    disturbances = np.zeros((n, horizon, 1))
    states = np.zeros((n, horizon + 1, state_dim))
    states[:, 0, :] = rng.normal(size=(n, state_dim))
    for time in range(horizon):
        states[:, time + 1, :] = 0.5 * states[:, time, :] + actions[:, time, :]
    return TrajectoryBatch(
        states=states,
        actions=actions,
        disturbances=disturbances,
        scenario_type=["linear"] * n,
        split="model_train",
        system_id="two_tank",
    )


def test_res_mlp_learns_linear_dynamics_and_is_strictly_markovian() -> None:
    pytest.importorskip("torch")
    from scs.models.res_mlp_world import ResMLPWorldModel

    train = _linear_batch()
    model = ResMLPWorldModel(
        random_state=0, hidden_dim=32, num_blocks=2, epochs=40, learning_rate=1e-2, state_noise_std=0.0
    )
    model.fit(train)
    assert model.train_losses[-1] < model.train_losses[0]

    rolled = model.predict_rollouts(train.states[:, 0], train.actions[:, :3], train.disturbances[:, :3])
    assert rolled.shape == (train.n_trajectories, 4, train.states.shape[-1])
    assert np.isfinite(rolled).all()
    assert np.mean((rolled[:, 1:] - train.states[:, 1:4]) ** 2) < np.mean(
        (train.states[:, :1] - train.states[:, 1:4]) ** 2
    )

    # Strictly Markovian: 3-step rollout must equal 3 chained single-step rollouts (no hidden state).
    cur = train.states[:, 0]
    for step in range(3):
        cur = model.predict_rollouts(cur, train.actions[:, step : step + 1], train.disturbances[:, step : step + 1])[
            :, 1
        ]
    np.testing.assert_allclose(rolled[:, 3], cur, atol=1e-6)


def test_res_mlp_project_noise_history_and_pickle_roundtrip() -> None:
    pytest.importorskip("torch")
    from scs.models.res_mlp_world import ResMLPWorldModel

    train = _linear_batch()
    model = ResMLPWorldModel(random_state=1, hidden_dim=16, num_blocks=1, epochs=5, state_noise_std=0.05)
    model.fit(train)
    initial, actions, dist = train.states[:, 0], train.actions[:, :3], train.disturbances[:, :3]
    plain = model.predict_rollouts(initial, actions, dist)

    def pin(step: int, states: np.ndarray) -> np.ndarray:
        del step
        out = states.copy()
        out[:, 0] = 5.0
        return out

    pinned = model.predict_rollouts(initial, actions, dist, project=pin)
    np.testing.assert_allclose(pinned[:, 1:, 0], 5.0)
    assert not np.allclose(pinned[:, 1:, 1], plain[:, 1:, 1])

    noisy = model.predict_rollouts(initial, actions, dist, noise=np.full((len(initial), 3, 2), 0.25))
    assert not np.allclose(noisy, plain)

    with_hist = model.predict_rollouts(initial, actions, dist, history=np.ones((len(initial), 2, 5)))
    np.testing.assert_allclose(plain, with_hist)
    with pytest.raises(ValueError, match="history"):
        model.predict_rollouts(initial, actions, dist, history=np.ones((len(initial) + 1, 2, 5)))

    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict_rollouts(initial, actions, dist), plain, atol=1e-7)


def test_res_mlp_early_stopping_and_ensemble_determinism() -> None:
    pytest.importorskip("torch")
    from scs.models.base import subset_batch, time_blocked_split, validation_rmse
    from scs.models.ensemble_res_mlp import EnsembleResMLPModel
    from scs.models.res_mlp_world import ResMLPWorldModel

    train = _linear_batch()
    model = ResMLPWorldModel(
        random_state=0,
        hidden_dim=16,
        num_blocks=1,
        epochs=12,
        learning_rate=1e-2,
        early_stopping=True,
        validation_fraction=0.25,
        validation_gap=1,
        check_every=3,
        patience=2,
    )
    model.fit(train)
    assert model.validation_curve and model.selected_epochs in {ep for ep, _ in model.validation_curve}
    best = min(score for _, score in model.validation_curve)
    _, val_rows = time_blocked_split(train.n_trajectories, 0.25, 1)
    assert validation_rmse(model, subset_batch(train, val_rows)) == pytest.approx(best, rel=1e-4)

    ens_seq = EnsembleResMLPModel(random_state=0, n_members=2, hidden_dim=12, num_blocks=1, epochs=3, workers=1)
    ens_par = EnsembleResMLPModel(random_state=0, n_members=2, hidden_dim=12, num_blocks=1, epochs=3, workers=2)
    assert ens_seq.members[0].random_state != 0
    assert len({m.random_state for m in ens_seq.members}) == 2
    ens_seq.fit(train)
    ens_par.fit(train)
    p_seq = ens_seq.predict_rollouts(train.states[:, 0], train.actions, train.disturbances)
    p_par = ens_par.predict_rollouts(train.states[:, 0], train.actions, train.disturbances)
    np.testing.assert_allclose(p_seq, p_par, atol=1e-5)
    samples = ens_seq.predict_rollout_samples(train.states[0, 0], train.actions[0], train.disturbances[0], n_samples=3)
    assert samples.shape == (3, train.states.shape[1], train.states.shape[2])
    assert np.isfinite(samples).all()
