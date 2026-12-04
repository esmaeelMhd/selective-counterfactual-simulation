"""Math, shape, invariance, and conformal validity tests for event-aware refusal signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scs.experiments.event_aware import (
    bad_event_from_peaks,
    binary_entropy,
    compute_event_aware_scores,
    effluent_peaks,
    split_conformal_quantile,
    summarize_event_aware_results,
)
from scs.systems.bsm1 import EFFLUENT_LIMITS, MEASURED_NAMES, STATE_DIM, effluent_measurements

LIMITS = np.array([EFFLUENT_LIMITS[name] for name in MEASURED_NAMES], dtype=float)


def test_effluent_peaks_matches_bsm1_scalar_measurement() -> None:
    rng = np.random.default_rng(7)
    states = rng.uniform(0.0, 25.0, size=(4, 12, STATE_DIM))
    peaks = effluent_peaks(states)
    assert peaks.shape == (4, 12 - 12 + 5)
    for i in range(4):
        expected = effluent_measurements(states[i]).max(axis=0)
        np.testing.assert_allclose(peaks[i], expected, rtol=1e-12, atol=1e-12)

    # Also verify 4D ensemble layout (M, N, T, 136) -> (M, N, 5).
    ens = rng.uniform(0.0, 25.0, size=(3, 4, 10, STATE_DIM))
    ens_peaks = effluent_peaks(ens)
    assert ens_peaks.shape == (3, 4, 5)
    np.testing.assert_allclose(ens_peaks[2, 1], effluent_measurements(ens[2, 1]).max(axis=0), rtol=1e-12)


def test_binary_entropy_bounds_and_symmetry() -> None:
    probs = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    ent = binary_entropy(probs)
    assert ent[0] == 0.0 and ent[-1] == 0.0
    assert ent[1] == pytest.approx(ent[3], abs=1e-12)
    assert ent[2] == pytest.approx(np.log(2.0), abs=1e-12)
    assert ent[2] > ent[1] > ent[0]


def test_split_conformal_quantile_rank_and_marginal_coverage() -> None:
    # Exact finite-sample rank: ceil((9 + 1) * 0.9) = 9 -> 9th order statistic.
    ordered = np.arange(1.0, 10.0)[:, None]
    assert split_conformal_quantile(ordered, alpha=0.10)[0] == pytest.approx(9.0)

    rng = np.random.default_rng(42)
    coverages = []
    for _ in range(40):
        cal_r = np.abs(rng.standard_t(df=4, size=(200, 5)))
        test_r = np.abs(rng.standard_t(df=4, size=(200, 5)))
        q = split_conformal_quantile(cal_r, alpha=0.10)
        coverages.append((test_r <= q[None, :]).mean(axis=0))
    marginal = np.mean(coverages, axis=0)
    assert np.all(marginal >= 0.895)


def test_event_aware_scores_order_boundary_proximity_and_handle_nonfinite() -> None:
    rng = np.random.default_rng(11)
    n_cal = 80
    cal_true = LIMITS[None, :] + rng.normal(0.0, 1.0, size=(n_cal, 5))
    cal_pred = cal_true + rng.normal(0.0, 0.25, size=(n_cal, 5))

    # Scenario 0: far from every limit; Scenario 1: right on the TN limit (18.0); Scenario 2: non-finite.
    test_pred = np.array(
        [
            LIMITS + np.array([5.0, 8.0, 20.0, 10.0, 5.0]),
            LIMITS + np.array([5.0, 0.05, 20.0, 10.0, 5.0]),
            LIMITS + np.array([5.0, np.nan, 20.0, 10.0, 5.0]),
        ],
        dtype=float,
    )
    cal_mem = cal_pred[None, :, :] + rng.normal(0.0, 0.15, size=(5, n_cal, 5))
    test_mem = np.repeat(test_pred[None, :, :], 5, axis=0)
    # Give scenario 1 split votes around TN=18.0 (3 above, 2 below) and larger spread.
    test_mem[:, 1, 1] = np.array([17.5, 17.8, 18.2, 18.4, 18.6])
    test_mem[:, 0, 1] = test_pred[0, 1] + np.array([-0.05, -0.02, 0.0, 0.02, 0.05])

    scores, meta = compute_event_aware_scores(
        cal_true,
        cal_pred,
        test_pred,
        LIMITS,
        cal_finite=np.ones(n_cal, dtype=bool),
        test_finite=np.array([True, True, False]),
        cal_member_peaks=cal_mem,
        test_member_peaks=test_mem,
        alpha=0.10,
    )

    for name in ("event_margin_only", "effluent_uncertainty_only", "event_vote_entropy", "conformal_event_margin"):
        s = scores[name]
        assert s.shape == (3,)
        assert s[0] < s[1]
        assert np.isposinf(s[2])

    assert bool(meta["conformal_accept"][0]) is True
    assert bool(meta["conformal_accept"][1]) is False
    assert bool(meta["conformal_accept"][2]) is False


def test_bad_event_from_peaks_marks_nonfinite_bad() -> None:
    true_p = np.array([[5.0, 19.0, 50.0, 10.0, 5.0], [5.0, 17.0, 50.0, 10.0, 5.0]])
    pred_p = np.array([[5.0, 19.0, 50.0, 10.0, 5.0], [5.0, 19.0, 50.0, 10.0, 5.0]])
    out = bad_event_from_peaks(true_p, pred_p, LIMITS, finite_mask=np.array([False, True]))
    assert out.tolist() == [True, True]


def test_summarize_event_aware_results_includes_provenance() -> None:
    ea_df = pd.DataFrame(
        [
            {
                "seed": 0,
                "model_id": "ensemble_lstm",
                "coverage": 0.05,
                "judge_id": "conformal_event_margin",
                "false_accept_rate": 0.01,
                "random_far": 0.25,
                "absolute_margin": 0.24,
                "git_commit": "abc1234567890",
                "git_dirty": False,
                "stage_b_git_commit": "692e15ae6f9f5c664439519cb959485372a16335",
                "stage_b_protocol_sha256": "3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9",
            }
        ]
    )
    conf_df = pd.DataFrame(
        [
            {
                "seed": 0,
                "model_id": "ensemble_lstm",
                "split": "all",
                "alpha": 0.10,
                "conformal_method": "bonferroni_simultaneous",
                "n_scenarios": 100,
                "accepted_count": 40,
                "coverage": 0.40,
                "false_accept_rate": 0.12,
                "marginal_false_accept_rate": 0.048,
                "split_bad_share": 0.25,
                "git_commit": "abc1234567890",
                "git_dirty": False,
                "stage_b_git_commit": "692e15ae6f9f5c664439519cb959485372a16335",
                "stage_b_protocol_sha256": "3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9",
            }
        ]
    )
    sb_df = pd.DataFrame(
        [
            {
                "seed": 0,
                "model_id": "ensemble_lstm",
                "eligible": True,
                "badness_target": "bad_event",
                "coverage": 0.05,
                "judge_id": "random_baseline",
                "false_accept_rate": 0.25,
                "random_far": 0.25,
                "absolute_margin": 0.0,
                "git_commit": "692e15ae6f9f5c664439519cb959485372a16335",
                "git_dirty": False,
                "protocol_sha256": "3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9",
            }
        ]
    )
    summary = summarize_event_aware_results(ea_df, conf_df, sb_df, bootstrap_samples=20, bootstrap_seed=7)
    assert summary["alpha"] == pytest.approx(0.10)
    assert summary["conformal_method"] == "bonferroni_simultaneous"
    assert summary["conformal_90_abstention"]["ensemble_lstm"]["all"]["mean_marginal_risk"] == pytest.approx(
        0.40 * 0.12
    )
    assert summary["provenance"]["git_commit"] == "abc1234567890"
    assert summary["provenance"]["git_dirty"] is False
    assert summary["provenance"]["stage_b_git_commit"] == "692e15ae6f9f5c664439519cb959485372a16335"
    assert summary["provenance"]["stage_b_git_dirty"] is False
    assert (
        summary["provenance"]["stage_b_protocol_sha256"]
        == "3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9"
    )


def test_simultaneous_bonferroni_conformal_controls_joint_5_channel_marginal_risk() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test = 200, 200
    joint_cov = []
    marg_risks = []
    for _ in range(30):
        cal_true = LIMITS[None, :] + rng.normal(0.0, 2.0, size=(n_cal, 5))
        cal_pred = cal_true + rng.standard_t(df=4, size=(n_cal, 5)) * 0.4
        test_true = LIMITS[None, :] + rng.normal(0.0, 2.0, size=(n_test, 5))
        test_pred = test_true + rng.standard_t(df=4, size=(n_test, 5)) * 0.4

        _, meta = compute_event_aware_scores(
            cal_true,
            cal_pred,
            test_pred,
            LIMITS,
            cal_finite=np.ones(n_cal, dtype=bool),
            test_finite=np.ones(n_test, dtype=bool),
            alpha=0.10,
        )
        assert meta["conformal_method"] == "bonferroni_simultaneous"
        assert meta["alpha_per_channel"] == pytest.approx(0.10 / 5)
        q = np.asarray(meta["conformal_q"], dtype=float)
        joint_cov.append(float(np.all(np.abs(test_true - test_pred) <= q[None, :], axis=-1).mean()))
        bad = bad_event_from_peaks(test_true, test_pred, LIMITS)
        accept = np.asarray(meta["conformal_accept"], dtype=bool)
        marg_risks.append(float(np.mean(bad & accept)))

    # Under exact exchangeability, Bonferroni alpha/5 guarantees joint 5-channel coverage >= 0.90
    # and marginal false-accept risk P(bad_event & accept) <= 0.10.
    assert float(np.mean(joint_cov)) >= 0.90
    assert float(np.mean(marg_risks)) <= 0.10
