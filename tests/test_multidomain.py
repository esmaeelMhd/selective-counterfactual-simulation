"""Tests for generalized signed-limit selective risk evaluation and multidomain runner."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scs.experiments.bsm1_followup import evaluate_selective_risk_methods
from scs.experiments.event_aware import bad_event_from_peaks


def test_signed_bad_event_and_all_eight_selective_risk_methods() -> None:
    rng = np.random.default_rng(11)
    limits = np.array([4.20, 313.15, 0.0], dtype=float)
    directions = np.array([1.0, 1.0, -1.0], dtype=float)
    scales = np.array([0.50, 20.0, 0.05], dtype=float)

    n_cal, n_test = 60, 80
    cal_true = rng.normal(loc=[4.15, 310.0, 0.01], scale=[0.12, 8.0, 0.04], size=(n_cal, 3))
    cal_pred = cal_true + rng.normal(scale=[0.02, 1.2, 0.006], size=(n_cal, 3))
    test_true = rng.normal(loc=[4.20, 312.0, -0.01], scale=[0.15, 9.0, 0.05], size=(n_test, 3))
    test_pred = test_true + rng.normal(scale=[0.03, 1.8, 0.008], size=(n_test, 3))
    cal_cov = rng.normal(size=(n_cal, 6))
    test_cov = np.vstack([rng.normal(size=(40, 6)), rng.normal(loc=1.5, size=(40, 6))])
    split_labels = np.array(["id_holdout"] * 40 + ["shifted"] * 40)

    bad = bad_event_from_peaks(test_true, test_pred, limits, directions=directions)
    assert bad.shape == (n_test,) and bad.dtype == bool

    rows = evaluate_selective_risk_methods(
        cal_true_peaks=cal_true,
        cal_pred_peaks=cal_pred,
        cal_finite=np.ones(n_cal, dtype=bool),
        cal_member_peaks=None,
        cal_covariates=cal_cov,
        test_true_peaks=test_true,
        test_pred_peaks=test_pred,
        test_finite=np.ones(n_test, dtype=bool),
        test_member_peaks=None,
        test_covariates=test_cov,
        test_split_labels=split_labels,
        limits=limits,
        alpha=0.10,
        delta=0.10,
        seed=0,
        directions=directions,
        channel_scales=scales,
        exog_dim=6,
    )
    frame = pd.DataFrame(rows)
    assert set(frame["split"]) == {"all", "id_holdout", "shifted"}
    assert frame["method_id"].nunique() == 8
    assert np.isfinite(frame["coverage"]).all()
    assert np.isfinite(frame["marginal_risk"]).all()
    # Shifted split should exhibit higher domain AUC than ID holdout.
    auc_id = float(frame[frame["split"] == "id_holdout"]["domain_auc"].iloc[0])
    auc_sh = float(frame[frame["split"] == "shifted"]["domain_auc"].iloc[0])
    assert auc_sh > auc_id + 0.15


def test_multidomain_uva_padova_smoke_end_to_end(tmp_path) -> None:
    pytest.importorskip("torch")
    from scs.experiments.multidomain import run_multidomain_benchmark

    out = run_multidomain_benchmark(
        "uva_padova",
        seeds=[0],
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        workers=1,
        use_cache=False,
        runtime_overrides={
            "lstm_epochs": 2,
            "res_mlp_epochs": 2,
            "lstm_hidden": 16,
            "res_mlp_hidden": 16,
            "ensemble_members": 2,
            "early_stopping": False,
        },
        data_kwargs={"n_train": 10, "n_cal_id": 6, "n_cal_control": 6, "n_test_per_split": 6},
        bootstrap_samples=20,
    )
    for key in ("eligibility", "ranking", "selective_risk", "summary"):
        assert out[key].is_file()
    summary = json.loads(out["summary"].read_text(encoding="utf-8"))
    assert summary["system_id"] == "uva_padova"
    assert summary["safety_limits"] == [70.0, 180.0]
    assert summary["safety_directions"] == [-1.0, 1.0]
    elig = pd.read_csv(out["eligibility"])
    assert len(elig) == 6
    sel = pd.read_csv(out["selective_risk"])
    assert sel["method_id"].nunique() == 8
