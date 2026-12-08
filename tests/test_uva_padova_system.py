"""Unit and physics tests for the UVa/Padova 2008 Type 1 Diabetes simulator."""

from __future__ import annotations

import numpy as np

from scs.experiments.registry import split_overlap_report
from scs.systems.uva_padova import (
    HELD_OUT_PATIENTS,
    HISTORY_STEPS,
    HORIZON_STEPS,
    TRAIN_PATIENTS,
    generate_uva_padova_dataset,
    load_patient_tables,
    simulate_uva_padova_batch,
    uva_padova_bad_event,
    uva_padova_exogenous_covariates,
    uva_padova_safety_extrema,
)


def test_patient_cohorts_are_disjoint_and_present() -> None:
    params, quest = load_patient_tables()
    known = set(params["Name"]) & set(quest["Name"])
    train_set = set(TRAIN_PATIENTS)
    held_set = set(HELD_OUT_PATIENTS)
    assert train_set.isdisjoint(held_set)
    assert train_set.issubset(known)
    assert held_set.issubset(known)


def test_ode_steady_state_and_meal_bolus_monotonicity() -> None:
    params, quest = load_patient_tables()
    row = params.set_index("Name").loc["adult#001"]
    cr = float(quest.set_index("Name").loc["adult#001", "CR"])
    basal = float(row["u2ss"]) * float(row["BW"]) / 6000.0

    n_min = 180
    cho = np.zeros((3, n_min), dtype=float)
    ins = np.full((3, n_min), basal, dtype=float)
    # Episode 0: fasting steady state; Episode 1: unbolused 60g meal; Episode 2: bolused 60g meal.
    cho[1, 10] = 60.0
    cho[2, 10] = 60.0
    ins[2, 10:15] += (60.0 / cr) / 5.0

    bg, full_states = simulate_uva_padova_batch(["adult#001"] * 3, cho, ins)
    assert bg.shape == (3, n_min + 1)
    assert full_states.shape == (3, n_min + 1, 13)
    assert np.isfinite(bg).all()
    # Fasting BG stays near steady state.
    assert np.max(np.abs(bg[0] - bg[0, 0])) < 1.0
    # Unbolused meal elevates BG strongly; CR bolus reduces peak and late postprandial BG.
    assert bg[1].max() > bg[0, 0] + 60.0
    assert bg[2].max() < bg[1].max() - 10.0
    assert bg[2, -1] < bg[1, -1] - 30.0


def test_dataset_shapes_determinism_and_split_separation(tmp_path) -> None:
    ds1 = generate_uva_padova_dataset(
        seed=0, n_train=6, n_cal_id=4, n_cal_control=4, n_test_per_split=4, cache_dir=tmp_path
    )
    ds2 = generate_uva_padova_dataset(
        seed=0, n_train=6, n_cal_id=4, n_cal_control=4, n_test_per_split=4, cache_dir=None
    )
    assert set(ds1) == {
        "model_train",
        "judge_calibration_id",
        "judge_calibration_control",
        "judge_test_id_holdout",
        "judge_test_dosing_shift",
        "judge_test_patient_meal_shift",
        "judge_test_combined_shift",
    }
    for name, b1 in ds1.items():
        b2 = ds2[name]
        assert b1.states.shape[1:] == (HORIZON_STEPS + 1, 1)
        assert b1.actions.shape[1:] == (HORIZON_STEPS, 1)
        assert b1.disturbances.shape[1:] == (HORIZON_STEPS, 4)
        assert b1.measured_history is not None
        assert b1.measured_history.shape[1:] == (HISTORY_STEPS, 6)
        assert np.isfinite(b1.states).all()
        assert np.isfinite(b1.measured_history).all()
        assert np.allclose(b1.states, b2.states)
        cov = uva_padova_exogenous_covariates(b1.actions, b1.disturbances)
        assert cov.shape == (b1.n_trajectories, 9)
        assert np.isfinite(cov).all()

    assert split_overlap_report(ds1)["overlap_count"] == 0
    # Reloading from cache returns identical arrays.
    ds_cached = generate_uva_padova_dataset(
        seed=0, n_train=6, n_cal_id=4, n_cal_control=4, n_test_per_split=4, cache_dir=tmp_path
    )
    assert np.allclose(ds_cached["model_train"].states, ds1["model_train"].states)


def test_signed_safety_extrema_and_bad_event() -> None:
    # 3 episodes: (safe [90..150], hypo [60..140], hyper [90..210]).
    true_states = np.array(
        [
            [[90.0], [120.0], [150.0]],
            [[60.0], [100.0], [140.0]],
            [[90.0], [160.0], [210.0]],
        ]
    )
    pred_states = np.array(
        [
            [[95.0], [115.0], [155.0]],  # matches safe
            [[75.0], [110.0], [145.0]],  # misses hypo (<70)
            [[95.0], [165.0], [195.0]],  # matches hyper (>180)
        ]
    )
    true_ex = uva_padova_safety_extrema(true_states)
    pred_ex = uva_padova_safety_extrema(pred_states)
    assert np.allclose(true_ex, [[90.0, 150.0], [60.0, 140.0], [90.0, 210.0]])
    bad = uva_padova_bad_event(true_ex, pred_ex, finite_mask=np.array([True, True, True]))
    assert bad.tolist() == [False, True, False]
    bad_nonfin = uva_padova_bad_event(true_ex, pred_ex, finite_mask=np.array([False, True, True]))
    assert bad_nonfin.tolist() == [True, True, False]
