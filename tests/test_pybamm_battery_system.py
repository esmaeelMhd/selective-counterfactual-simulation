"""Unit and physics tests for the PyBaMM SPMe Li-ion battery simulator (optional extra)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pybamm")

from scs.experiments.event_aware import compute_event_aware_scores
from scs.experiments.registry import split_overlap_report
from scs.experiments.selective_risk import label_free_event_risk_score
from scs.systems.pybamm_battery import (
    HISTORY_STEPS,
    HORIZON_STEPS,
    SAFETY_CHANNEL_SCALES,
    SAFETY_DIRECTIONS,
    SAFETY_LIMITS,
    _solve_chunk,
    generate_pybamm_battery_dataset,
    pybamm_bad_event,
    pybamm_exogenous_covariates,
    pybamm_safety_extrema,
)


def test_pybamm_physics_monotonicity_in_c_rate() -> None:
    specs = np.array(
        [
            [0.25, 0.5, 0.6, 0.6, 0.6, 298.15, 0.005],
            [0.25, 0.5, 1.8, 1.8, 1.8, 298.15, 0.005],
        ],
        dtype=float,
    )
    states, actions, dists, hist = _solve_chunk(specs)
    assert states.shape == (2, HORIZON_STEPS + 1, 3)
    assert actions.shape == (2, HORIZON_STEPS, 1)
    assert dists.shape == (2, HORIZON_STEPS, 1)
    assert hist.shape == (2, HISTORY_STEPS, 5)
    assert np.isfinite(states).all()
    ex = pybamm_safety_extrema(states)
    # Higher C-rate produces higher peak voltage, higher peak temperature, and lower (more negative) plating potential.
    assert ex[1, 0] > ex[0, 0] + 0.15
    assert ex[1, 1] > ex[0, 1] + 5.0
    assert ex[1, 2] < ex[0, 2] - 0.02


def test_pybamm_dataset_shapes_determinism_and_no_overlap(tmp_path) -> None:
    ds1 = generate_pybamm_battery_dataset(
        seed=0, n_train=4, n_cal_id=4, n_cal_control=4, n_test_per_split=4, workers=1, cache_dir=tmp_path
    )
    ds2 = generate_pybamm_battery_dataset(
        seed=0, n_train=4, n_cal_id=4, n_cal_control=4, n_test_per_split=4, workers=1, cache_dir=None
    )
    assert len(ds1) == 7
    for name, b1 in ds1.items():
        b2 = ds2[name]
        assert b1.states.shape == (b1.n_trajectories, HORIZON_STEPS + 1, 3)
        assert b1.measured_history is not None
        assert b1.measured_history.shape == (b1.n_trajectories, HISTORY_STEPS, 5)
        assert np.allclose(b1.states, b2.states)
        cov = pybamm_exogenous_covariates(b1.actions, b1.disturbances)
        assert cov.shape == (b1.n_trajectories, 6)
        assert np.isfinite(cov).all()
    assert split_overlap_report(ds1)["overlap_count"] == 0


def test_pybamm_signed_limits_and_zero_threshold_scores() -> None:
    # Plating limit is 0.0 V: ensure zero-threshold channel never triggers div-by-zero.
    true_ex = np.array([[4.10, 305.0, 0.02], [4.25, 305.0, 0.02], [4.10, 305.0, -0.02]], dtype=float)
    pred_ex = np.array([[4.12, 306.0, 0.01], [4.18, 306.0, 0.01], [4.12, 306.0, 0.01]], dtype=float)
    bad = pybamm_bad_event(true_ex, pred_ex, finite_mask=np.ones(3, dtype=bool))
    assert bad.tolist() == [False, True, True]

    rng = np.random.default_rng(7)
    cal_true = rng.normal(loc=[4.15, 310.0, 0.0], scale=[0.1, 6.0, 0.03], size=(20, 3))
    cal_pred = cal_true + rng.normal(scale=[0.02, 1.0, 0.005], size=(20, 3))
    test_pred = rng.normal(loc=[4.15, 310.0, 0.0], scale=[0.1, 6.0, 0.03], size=(12, 3))
    cal_mem = cal_pred[None, :, :] + rng.normal(scale=[0.01, 0.5, 0.003], size=(3, 20, 3))
    test_mem = test_pred[None, :, :] + rng.normal(scale=[0.01, 0.5, 0.003], size=(3, 12, 3))

    ea_scores, _ = compute_event_aware_scores(
        cal_true,
        cal_pred,
        test_pred,
        SAFETY_LIMITS,
        cal_finite=np.ones(20, dtype=bool),
        test_finite=np.ones(12, dtype=bool),
        cal_member_peaks=cal_mem,
        test_member_peaks=test_mem,
        directions=SAFETY_DIRECTIONS,
        channel_scales=SAFETY_CHANNEL_SCALES,
    )
    for arr in ea_scores.values():
        assert np.isfinite(arr).all()

    c_sc, t_sc, c_s, t_s = label_free_event_risk_score(
        cal_pred,
        test_pred,
        SAFETY_LIMITS,
        cal_finite=np.ones(20, dtype=bool),
        test_finite=np.ones(12, dtype=bool),
        channel_scales=SAFETY_CHANNEL_SCALES,
    )
    assert np.isfinite(c_sc).all() and np.isfinite(t_sc).all()
    assert np.all(c_s > 0.0) and np.all(t_s > 0.0)
