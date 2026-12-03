from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scs.experiments.registry import split_overlap_report
from scs.systems.base import SafetySystem
from scs.systems.hopper_safety import (
    ACTION_CLIP_NOMINAL,
    HopperSafetySystem,
    append_deterministic_distractors,
    generate_hopper_spike_dataset,
)


def test_hopper_safety_system_events_mask_and_deterministic_distractors() -> None:
    sys_clean = HopperSafetySystem(n_distractors=0)
    assert isinstance(sys_clean, SafetySystem)
    assert sys_clean.state_dim == 11
    assert sys_clean.action_dim == 3
    assert sys_clean.disturbance_dim == 0
    assert sys_clean.has_full_state_invariants is False
    assert sys_clean.event_names == ("unsafe_fall",)
    assert sys_clean.physical_state_mask is not None
    assert sys_clean.physical_state_mask.shape == (11,) and bool(sys_clean.physical_state_mask.all())

    states = np.zeros((3, 5, 11), dtype=float)
    states[:, :, 0] = 1.2  # healthy height
    states[1, 3, 0] = 0.65  # height violation at step 3
    states[2, 2, 1] = 0.25  # pitch angle violation at step 2
    step_ev = sys_clean.evaluate_step_events(states)
    traj_ev = sys_clean.evaluate_events(states)
    assert step_ev.shape == (3, 5, 1) and step_ev.dtype == bool
    assert traj_ev.shape == (3, 1) and traj_ev.dtype == bool
    assert traj_ev[:, 0].tolist() == [False, True, True]

    sys_dist = HopperSafetySystem(n_distractors=10)
    assert sys_dist.state_dim == 21
    assert sys_dist.physical_state_mask is not None
    assert sys_dist.physical_state_mask.shape == (21,)
    assert int(sys_dist.physical_state_mask.sum()) == 11
    assert bool(sys_dist.physical_state_mask[:11].all())
    assert not bool(sys_dist.physical_state_mask[11:].any())

    aug_a = append_deterministic_distractors(states, n_distractors=10, seed=42)
    aug_b = append_deterministic_distractors(states, n_distractors=10, seed=42)
    assert aug_a.shape == (3, 5, 21)
    assert np.array_equal(aug_a, aug_b)
    assert np.array_equal(aug_a[..., :11], states)
    # Distractors do not alter physical event evaluation
    assert np.array_equal(sys_dist.evaluate_events(aug_a), traj_ev)


def test_hopper_spike_dataset_generation_is_deterministic_disjoint_and_in_range(tmp_path: Path) -> None:
    pytest.importorskip("gymnasium")
    pytest.importorskip("mujoco")

    ds1 = generate_hopper_spike_dataset(
        seed=0,
        horizon=16,
        n_train=20,
        n_cal_id=10,
        n_cal_shift=10,
        n_test_id=10,
        n_test_action_shift=12,
        n_test_boundary_combo=12,
        n_distractors=0,
        policy_iters=8,
        cache_dir=tmp_path / "cache",
    )
    ds2 = generate_hopper_spike_dataset(
        seed=0,
        horizon=16,
        n_train=20,
        n_cal_id=10,
        n_cal_shift=10,
        n_test_id=10,
        n_test_action_shift=12,
        n_test_boundary_combo=12,
        n_distractors=0,
        policy_iters=8,
        cache_dir=tmp_path / "cache",
    )
    expected_splits = {
        "model_train",
        "judge_calibration_id",
        "judge_calibration_shift",
        "judge_test_id",
        "judge_test_action_shift",
        "judge_test_boundary_combo",
    }
    assert set(ds1.keys()) == expected_splits
    for split, batch in ds1.items():
        assert batch.states.shape[1:] == (17, 11)
        assert batch.actions.shape[1:] == (16, 3)
        assert batch.disturbances.shape[1:] == (16, 0)
        assert batch.event_labels is not None and batch.event_labels.shape == (batch.n_trajectories, 1)
        assert batch.step_events is not None and batch.step_events.shape == (batch.n_trajectories, 17, 1)
        assert batch.event_names == ("unsafe_fall",)
        assert np.allclose(batch.states, ds2[split].states)
        assert np.allclose(batch.actions, ds2[split].actions)

    # Boundary-combo split stays strictly within nominal torque bounds
    boundary = ds1["judge_test_boundary_combo"]
    assert float(np.max(np.abs(boundary.actions))) <= ACTION_CLIP_NOMINAL + 1e-9

    # Nominal train & calibration splits contain non-degenerate fall examples for safety probes
    train_rate = float(ds1["model_train"].event_labels.mean())
    assert 0.02 < train_rate < 0.60, f"expected informative nominal fall rate, got {train_rate}"

    # Zero calibration/test scenario-hash overlap
    overlap = split_overlap_report(ds1)
    assert overlap["overlap_count"] == 0
