from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scs.data.schemas import load_batch, save_batch
from scs.models.base import RolloutArtifacts, predict_artifacts_compat, subset_batch
from scs.models.ensemble_mlp import EnsembleMLPModel
from scs.models.hold_last import HoldLastModel
from scs.signals import FULL_STATE_SIGNALS, available_signals, available_signals_for_system
from scs.systems.base import SafetySystem, TrajectoryBatch


def _zero_disturbance_batch(n: int = 8, horizon: int = 6, state_dim: int = 4, action_dim: int = 2) -> TrajectoryBatch:
    rng = np.random.default_rng(0)
    states = rng.normal(size=(n, horizon + 1, state_dim))
    actions = rng.uniform(-0.5, 0.5, size=(n, horizon, action_dim))
    disturbances = np.zeros((n, horizon, 0), dtype=float)
    step_events = (states[..., 0:1] > 0.5).astype(bool)
    event_labels = np.any(step_events[:, 1:, :], axis=1)
    return TrajectoryBatch(
        states=states,
        actions=actions,
        disturbances=disturbances,
        scenario_type=["nominal"] * n,
        split="model_train",
        system_id="synthetic_control",
        event_labels=event_labels,
        event_names=("limit_hit",),
        step_events=step_events,
    )


def test_trajectory_batch_event_fields_validation_and_subset() -> None:
    batch = _zero_disturbance_batch()
    assert batch.disturbances.shape == (8, 6, 0)
    assert batch.event_labels is not None and batch.event_labels.shape == (8, 1)
    assert batch.event_labels.dtype == bool
    assert batch.step_events is not None and batch.step_events.shape == (8, 7, 1)
    assert batch.event_names == ("limit_hit",)

    sub = subset_batch(batch, slice(2, 5))
    assert sub.n_trajectories == 3
    assert sub.event_labels is not None and sub.event_labels.shape == (3, 1)
    assert sub.step_events is not None and sub.step_events.shape == (3, 7, 1)
    assert sub.event_names == ("limit_hit",)

    with pytest.raises(ValueError, match="event_labels"):
        TrajectoryBatch(
            states=batch.states,
            actions=batch.actions,
            disturbances=batch.disturbances,
            scenario_type=batch.scenario_type,
            split=batch.split,
            system_id=batch.system_id,
            event_labels=np.zeros((batch.n_trajectories + 1, 1), dtype=bool),
        )

    with pytest.raises(ValueError, match="event_names"):
        TrajectoryBatch(
            states=batch.states,
            actions=batch.actions,
            disturbances=batch.disturbances,
            scenario_type=batch.scenario_type,
            split=batch.split,
            system_id=batch.system_id,
            event_labels=batch.event_labels,
            event_names=("a", "b"),
        )

    with pytest.raises(ValueError, match="step_events"):
        TrajectoryBatch(
            states=batch.states,
            actions=batch.actions,
            disturbances=batch.disturbances,
            scenario_type=batch.scenario_type,
            split=batch.split,
            system_id=batch.system_id,
            step_events=np.zeros((batch.n_trajectories, batch.horizon, 1), dtype=bool),
        )


def test_schema_round_trip_event_fields_and_legacy_npz_compat(tmp_path: Path) -> None:
    batch = _zero_disturbance_batch()
    v4_path = tmp_path / "v4_batch.npz"
    save_batch(batch, v4_path)
    loaded = load_batch(v4_path)
    assert loaded.disturbances.shape == (8, 6, 0)
    assert np.array_equal(loaded.event_labels, batch.event_labels)
    assert np.array_equal(loaded.step_events, batch.step_events)
    assert loaded.event_names == ("limit_hit",)

    legacy_path = tmp_path / "legacy_batch.npz"
    np.savez_compressed(
        legacy_path,
        states=batch.states,
        actions=batch.actions,
        disturbances=batch.disturbances,
        scenario_type=np.asarray(batch.scenario_type, dtype=str),
        split=np.asarray(batch.split),
        system_id=np.asarray(batch.system_id),
    )
    legacy = load_batch(legacy_path)
    assert legacy.event_labels is None
    assert legacy.step_events is None
    assert legacy.event_names is None


def test_rollout_artifacts_and_predict_artifacts_compat_with_legacy_models() -> None:
    batch = _zero_disturbance_batch(n=12, horizon=5, state_dim=3, action_dim=2)
    eval_events = lambda states: np.any(states[:, 1:, 0:1] > 0.3, axis=1)

    hold = HoldLastModel()
    hold.fit(batch)
    art_hold = predict_artifacts_compat(
        hold,
        batch.states[:4, 0, :],
        batch.actions[:4],
        batch.disturbances[:4],
        n_samples=3,
        evaluate_events=eval_events,
    )
    assert isinstance(art_hold, RolloutArtifacts)
    assert art_hold.states is not None and art_hold.states.shape == (4, 6, 3)
    assert art_hold.state_samples is None
    assert art_hold.latents is None
    assert art_hold.event_preds is not None and art_hold.event_preds.shape == (4, 1)
    assert art_hold.event_probs is None

    ens = EnsembleMLPModel(n_members=3, hidden_layer_sizes=(8,), max_iter=15, random_state=0)
    ens.fit(batch)
    art_ens = predict_artifacts_compat(
        ens,
        batch.states[:4, 0, :],
        batch.actions[:4],
        batch.disturbances[:4],
        n_samples=3,
        evaluate_events=eval_events,
    )
    assert art_ens.states is not None and art_ens.states.shape == (4, 6, 3)
    assert art_ens.state_samples is not None and art_ens.state_samples.shape == (3, 4, 6, 3)
    assert art_ens.event_preds is not None and art_ens.event_preds.shape == (4, 1)
    assert art_ens.event_probs is not None and art_ens.event_probs.shape == (4, 1)
    assert np.all((art_ens.event_probs >= 0.0) & (art_ens.event_probs <= 1.0))

    latent_only = RolloutArtifacts(
        states=None,
        latents=np.zeros((4, 6, 8), dtype=float),
        latent_samples=np.zeros((3, 4, 6, 8), dtype=float),
        latents_aligned=True,
        event_probs=np.full((4, 1), 0.25),
        event_preds=np.zeros((4, 1), dtype=bool),
    )
    assert latent_only.states is None
    assert latent_only.latents is not None and latent_only.latents.shape == (4, 6, 8)


def test_available_signals_for_system_uses_capabilities_and_preserves_bsm1() -> None:
    class _ControlSystem:
        system_id = "hopper_v5"
        state_dim = 11
        action_dim = 3
        disturbance_dim = 0
        event_names = ("unsafe_fall",)
        has_full_state_invariants = False
        physical_state_mask = np.ones(11, dtype=bool)

        def evaluate_events(self, states: np.ndarray) -> np.ndarray:
            return np.zeros((states.shape[0], 1), dtype=bool)

        def evaluate_step_events(self, states: np.ndarray) -> np.ndarray:
            return np.zeros((states.shape[0], states.shape[1], 1), dtype=bool)

    class _FullStateSystem:
        system_id = "custom_ode"
        has_full_state_invariants = True

    sys_ctrl = _ControlSystem()
    assert isinstance(sys_ctrl, SafetySystem) or hasattr(sys_ctrl, "evaluate_events")
    sigs_ctrl = available_signals_for_system(sys_ctrl)
    assert FULL_STATE_SIGNALS.isdisjoint(sigs_ctrl)
    assert "support_distance" in sigs_ctrl and "uncertainty_score" in sigs_ctrl

    sigs_full = available_signals_for_system(_FullStateSystem())
    assert FULL_STATE_SIGNALS.issubset(sigs_full)
    assert available_signals_for_system("bsm1") == available_signals("bsm1")
