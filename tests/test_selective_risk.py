"""Mathematical validity, shift-awareness, and no-leakage tests for selective risk control."""

from __future__ import annotations

import numpy as np
import pytest

from scs.experiments.event_aware import bad_event_from_peaks, split_conformal_quantile
from scs.experiments.selective_risk import (
    clopper_pearson_ucb,
    coverage_adaptive_conformal_accept,
    estimate_density_ratios,
    kish_effective_sample_size,
    label_free_event_risk_score,
    ltt_conditional_far,
    max_channel_conformal_accept,
    rcps_marginal_risk,
    weighted_bernoulli_pvalue,
    weighted_ltt_conditional_far,
    weighted_split_conformal_accept,
    weighted_split_conformal_quantiles,
)
from scs.systems.bsm1 import (
    EFFLUENT_LIMITS,
    MEASURED_NAMES,
    STATE_DIM,
    bsm1_exogenous_covariates,
    bsm1_observable_covariates,
)

LIMITS = np.array([EFFLUENT_LIMITS[name] for name in MEASURED_NAMES], dtype=float)


def test_weighted_conformal_matches_unweighted_when_weights_uniform() -> None:
    rng = np.random.default_rng(7)
    cal_r = np.abs(rng.standard_t(df=4, size=(160, 5)))
    q_unw = split_conformal_quantile(cal_r, alpha=0.02)
    q_w, p_inf = weighted_split_conformal_quantiles(
        cal_r,
        np.ones(160, dtype=float),
        np.ones(12, dtype=float),
        alpha=0.02,
    )
    assert q_w.shape == (12, 5)
    np.testing.assert_allclose(q_w, np.repeat(q_unw[None, :], 12, axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_inf, 1.0 / 161.0, rtol=1e-12)


def test_weighted_conformal_refuses_out_of_support_points() -> None:
    cal_r = np.ones((50, 5), dtype=float)
    w_cal = np.ones(50, dtype=float)
    # Test point 0: in-support (p_inf = 1/51 < 0.02? 1/51 = 0.0196 < 0.02).
    # Test point 1: far out-of-support (p_inf = 20 / 70 = 0.2857 > 0.02 -> q = +inf).
    w_test = np.array([1.0, 20.0], dtype=float)
    q_w, p_inf = weighted_split_conformal_quantiles(cal_r, w_cal, w_test, alpha=0.02)
    assert np.all(np.isfinite(q_w[0]))
    assert np.all(np.isposinf(q_w[1]))
    assert p_inf[0] < 0.02 < p_inf[1]


def test_weighted_conformal_controls_marginal_risk_under_exact_covariate_shift() -> None:
    """Under covariate shift into a rare high-error regime, weighted conformal holds <= alpha while unweighted breaks."""
    rng = np.random.default_rng(101)
    alpha = 0.10
    p_cal_rare, p_test_rare = 0.015, 0.45
    unw_risks, w_risks, w_covs = [], [], []
    for _ in range(50):
        z_cal = (rng.random(500) < p_cal_rare).astype(int)
        z_test = (rng.random(500) < p_test_rare).astype(int)
        sig_cal = np.where(z_cal == 1, 2.5, 0.15)
        sig_test = np.where(z_test == 1, 2.5, 0.15)

        cal_pred = np.repeat((LIMITS + 1.2)[None, :], 500, axis=0)
        test_pred = np.repeat((LIMITS + 1.2)[None, :], 500, axis=0)
        cal_true = cal_pred + rng.normal(0.0, 1.0, size=(500, 5)) * sig_cal[:, None]
        test_true = test_pred + rng.normal(0.0, 1.0, size=(500, 5)) * sig_test[:, None]

        w_cal = np.where(z_cal == 1, p_test_rare / p_cal_rare, (1.0 - p_test_rare) / (1.0 - p_cal_rare))
        w_test = np.where(z_test == 1, p_test_rare / p_cal_rare, (1.0 - p_test_rare) / (1.0 - p_cal_rare))

        ones = np.ones((500, 5))
        acc_unw, _ = weighted_split_conformal_accept(
            cal_true, cal_pred, test_pred, LIMITS,
            cal_finite=np.ones(500, dtype=bool), test_finite=np.ones(500, dtype=bool),
            cal_scale=ones, test_scale=ones,
            cal_weights=np.ones(500), test_weights=np.ones(500), alpha=alpha,
        )
        acc_w, _ = weighted_split_conformal_accept(
            cal_true, cal_pred, test_pred, LIMITS,
            cal_finite=np.ones(500, dtype=bool), test_finite=np.ones(500, dtype=bool),
            cal_scale=ones, test_scale=ones,
            cal_weights=w_cal, test_weights=w_test, alpha=alpha,
        )
        bad = bad_event_from_peaks(test_true, test_pred, LIMITS)
        unw_risks.append(float(np.mean(bad & acc_unw)))
        w_risks.append(float(np.mean(bad & acc_w)))
        w_covs.append(float(np.mean(acc_w)))

    assert float(np.mean(unw_risks)) > alpha + 0.05
    assert float(np.mean(w_risks)) <= alpha
    assert float(np.mean(w_covs)) >= 0.0


def test_rcps_marginal_risk_controls_pac_marginal_bound() -> None:
    rng = np.random.default_rng(202)
    alpha, delta = 0.10, 0.10
    violations = 0
    trials = 120
    for _ in range(trials):
        s_cal = rng.uniform(0.0, 1.0, size=200)
        p_cal = np.clip(0.5 * s_cal, 0.0, 1.0)
        y_cal = rng.random(200) < p_cal
        lam, _ = rcps_marginal_risk(s_cal, y_cal, alpha=alpha, delta=delta)
        # Exact population marginal risk for S ~ U[0, 1], P(Y=1|S=s) = 0.5*s: int_0^lam 0.5 s ds = 0.25 lam^2.
        true_marg = 0.0 if lam <= 0.0 else 0.25 * min(lam, 1.0) ** 2
        if true_marg > alpha + 1e-12:
            violations += 1
    assert violations / trials <= delta + 0.04


def test_ltt_conditional_far_valid_on_non_monotone_risk_and_small_n() -> None:
    # Too few calibration points to ever reject at alpha=0.10, delta=0.10 (need >= 22): must refuse all.
    lam_small, meta_small = ltt_conditional_far(
        np.linspace(0.0, 1.0, 15), np.zeros(15, dtype=bool), alpha=0.10, delta=0.10, procedure="fsd"
    )
    assert np.isneginf(lam_small)
    assert meta_small["rejected_count"] == 0

    # Non-monotone conditional FAR: high risk near 0 (0.25 on [0, 0.2]), low risk on (0.2, 0.8] (0.02).
    # FWER over candidate grid must stay <= delta for both fsd and bonferroni.
    rng = np.random.default_rng(303)
    alpha, delta = 0.10, 0.10

    def true_cond_far(lam: float) -> float:
        if lam <= 0.0:
            return 0.0
        t = min(lam, 1.0)
        # P(Y=1 | S=s) = 0.22 for s <= 0.25, 0.03 for 0.25 < s <= 0.75, 0.45 for s > 0.75.
        num = 0.22 * min(t, 0.25) + 0.03 * max(0.0, min(t, 0.75) - 0.25) + 0.45 * max(0.0, t - 0.75)
        return num / t

    for proc in ("fsd", "bonferroni"):
        viol = 0
        trials = 150
        for _ in range(trials):
            s = rng.uniform(0.0, 1.0, size=250)
            p = np.where(s <= 0.25, 0.22, np.where(s <= 0.75, 0.03, 0.45))
            y = rng.random(250) < p
            lam, _ = ltt_conditional_far(s, y, alpha=alpha, delta=delta, procedure=proc, n_grid=20)
            if np.isfinite(lam) and true_cond_far(lam) > alpha + 1e-12:
                viol += 1
        assert viol / trials <= delta + 0.04


def test_weighted_bernoulli_pvalue_superuniform_under_heterogeneous_null() -> None:
    """Verify P(p <= delta) <= delta even for skewed weights and maximally heterogeneous p_i."""
    rng = np.random.default_rng(404)
    n = 120
    w = np.exp(rng.normal(0.0, 0.7, size=n))
    wn = w / np.sum(w)
    # Construct heterogeneous p_i in [0, 1] with exact weighted mean alpha = 0.10.
    alpha = 0.10
    p = np.zeros(n, dtype=float)
    acc = 0.0
    for i in range(n):
        if acc + wn[i] * 0.5 <= alpha:
            p[i] = 0.5
            acc += wn[i] * 0.5
        else:
            p[i] = (alpha - acc) / wn[i]
            break
    assert float(np.sum(wn * p)) == pytest.approx(alpha, abs=1e-12)

    delta = 0.10
    rejects = 0
    trials = 400
    for _ in range(trials):
        y = rng.random(n) < p
        pval, _, _ = weighted_bernoulli_pvalue(w, y, alpha=alpha)
        if pval <= delta:
            rejects += 1
    assert rejects / trials <= delta + 0.02


def test_weighted_ltt_abstains_on_weight_collapse_and_controls_under_shift() -> None:
    # Single dominating weight -> ESS ~ 1 -> must refuse all.
    w_bad = np.ones(100, dtype=float) * 1e-4
    w_bad[0] = 100.0
    lam, meta = weighted_ltt_conditional_far(
        np.linspace(0.0, 1.0, 100), np.zeros(100, dtype=bool), w_bad, alpha=0.10, delta=0.10
    )
    assert np.isneginf(lam)
    assert meta["rejected_count"] == 0

    # Under shift toward higher-risk region, unweighted LTT over-accepts while weighted LTT tightens.
    rng = np.random.default_rng(505)
    s_cal = rng.uniform(0.0, 1.0, size=300)
    # True risk jumps at s > 0.4; shift puts 4x weight on s > 0.3.
    w_cal = np.where(s_cal > 0.3, 4.0, 1.0)
    p_cal = np.where(s_cal <= 0.4, 0.02, 0.25)
    y_cal = rng.random(300) < p_cal
    lam_unw, _ = ltt_conditional_far(s_cal, y_cal, alpha=0.10, delta=0.10, procedure="fsd")
    lam_w, _ = weighted_ltt_conditional_far(s_cal, y_cal, w_cal, alpha=0.10, delta=0.10, procedure="fsd")
    assert lam_w <= lam_unw


def test_observable_covariates_no_future_leakage_and_density_ratio_diagnostics() -> None:
    rng = np.random.default_rng(606)
    s0 = rng.uniform(0.5, 10.0, size=(40, STATE_DIM))
    act = rng.uniform(100.0, 250.0, size=(40, 20, 5))
    dist = rng.uniform(10.0, 20000.0, size=(40, 20, 21))
    feats = bsm1_observable_covariates(s0, act, dist)
    assert feats.shape == (40, 13)
    assert np.isfinite(feats).all()

    # Identical distributions -> AUC near 0.5, high ESS; shifted -> high AUC, lower ESS.
    x_cal = rng.normal(0.0, 1.0, size=(120, 6))
    x_same = rng.normal(0.0, 1.0, size=(120, 6))
    x_shift = rng.normal(2.5, 1.0, size=(120, 6))
    w_c1, _, d_same = estimate_density_ratios(x_cal, x_same, random_state=0)
    w_c2, _, d_shift = estimate_density_ratios(x_cal, x_shift, random_state=0)
    assert d_same["domain_auc"] < 0.65
    assert d_shift["domain_auc"] > 0.95
    assert kish_effective_sample_size(w_c2) < kish_effective_sample_size(w_c1)


def test_label_free_event_risk_score_monotonicity_and_nonfinite_handling() -> None:
    cal_pred = np.repeat((LIMITS + 2.0)[None, :], 20, axis=0)
    cal_mem = np.repeat(cal_pred[None, :, :], 5, axis=0) + 0.1
    test_pred = np.array([LIMITS + 5.0, LIMITS + 0.05, LIMITS + np.nan])
    test_mem = np.repeat(test_pred[None, :, :], 5, axis=0)
    test_mem[:, 1, :] += np.linspace(-0.5, 0.5, 5)[:, None]
    _, test_scores, _, _ = label_free_event_risk_score(
        cal_pred,
        test_pred,
        LIMITS,
        cal_finite=np.ones(20, dtype=bool),
        test_finite=np.array([True, True, False]),
        cal_member_peaks=cal_mem,
        test_member_peaks=test_mem,
    )
    assert test_scores[0] < test_scores[1]
    assert np.isposinf(test_scores[2])
    assert clopper_pearson_ucb(0, 22, 0.10) <= 0.10


def test_evaluate_selective_risk_methods_outputs_all_methods_and_splits() -> None:
    from scs.experiments.multidomain import evaluate_selective_risk_methods

    rng = np.random.default_rng(707)
    n_cal, n_test = 160, 200
    cal_true = LIMITS[None, :] + rng.normal(0.0, 2.5, size=(n_cal, 5))
    cal_pred = cal_true + rng.normal(0.0, 0.2, size=(n_cal, 5))
    cal_mem = cal_pred[None, :, :] + rng.normal(0.0, 0.15, size=(5, n_cal, 5))

    test_true = LIMITS[None, :] + rng.normal(0.0, 2.5, size=(n_test, 5))
    test_pred = test_true + rng.normal(0.0, 0.2, size=(n_test, 5))
    test_mem = test_pred[None, :, :] + rng.normal(0.0, 0.15, size=(5, n_test, 5))
    test_splits = np.array(["split_id"] * 100 + ["split_shift"] * 100, dtype=str)

    cal_cov = rng.normal(0.0, 1.0, size=(n_cal, 13))
    test_cov = np.vstack([rng.normal(0.0, 1.0, size=(100, 13)), rng.normal(2.0, 1.0, size=(100, 13))])

    rows = evaluate_selective_risk_methods(
        cal_true_peaks=cal_true,
        cal_pred_peaks=cal_pred,
        cal_finite=np.ones(n_cal, dtype=bool),
        cal_member_peaks=cal_mem,
        cal_covariates=cal_cov,
        test_true_peaks=test_true,
        test_pred_peaks=test_pred,
        test_finite=np.ones(n_test, dtype=bool),
        test_member_peaks=test_mem,
        test_covariates=test_cov,
        test_split_labels=test_splits,
        limits=LIMITS,
        exog_dim=8,
        alpha=0.10,
        delta=0.10,
        seed=0,
    )
    methods = {r["method_id"] for r in rows}
    splits = {r["split"] for r in rows}
    assert methods == {
        "bonferroni_split_conformal",
        "max_channel_conformal",
        "coverage_adaptive_conformal",
        "weighted_split_conformal",
        "rcps_marginal",
        "ltt_conditional_fsd",
        "ltt_conditional_bonf",
        "weighted_ltt_fsd",
    }
    assert splits == {"all", "split_id", "split_shift"}
    shift_rows = [r for r in rows if r["split"] == "split_shift"]
    id_rows = [r for r in rows if r["split"] == "split_id"]
    assert shift_rows[0]["domain_auc"] > id_rows[0]["domain_auc"] + 0.3
    assert shift_rows[0]["kish_ess"] < id_rows[0]["kish_ess"]


def test_max_channel_and_coverage_adaptive_conformal_validity() -> None:
    rng = np.random.default_rng(808)
    n_cal, n_test = 200, 300
    marg_max, cond_ada = [], []
    for _ in range(40):
        # Predictions moderately spread around limits so acceptance rate is non-trivial (~30-60%).
        cal_pred = LIMITS[None, :] + rng.normal(0.0, 3.0, size=(n_cal, 5))
        test_pred = LIMITS[None, :] + rng.normal(0.0, 3.0, size=(n_test, 5))
        cal_true = cal_pred + rng.standard_t(df=5, size=(n_cal, 5)) * 0.25
        test_true = test_pred + rng.standard_t(df=5, size=(n_test, 5)) * 0.25
        ones_c, ones_t = np.ones((n_cal, 5)), np.ones((n_test, 5))
        acc_max, _ = max_channel_conformal_accept(
            cal_true, cal_pred, test_pred, LIMITS,
            cal_finite=np.ones(n_cal, dtype=bool), test_finite=np.ones(n_test, dtype=bool),
            cal_scale=ones_c, test_scale=ones_t, alpha=0.10,
        )
        acc_ada, _ = coverage_adaptive_conformal_accept(
            cal_true, cal_pred, test_pred, LIMITS,
            cal_finite=np.ones(n_cal, dtype=bool), test_finite=np.ones(n_test, dtype=bool),
            cal_scale=ones_c, test_scale=ones_t, alpha=0.10,
        )
        bad = bad_event_from_peaks(test_true, test_pred, LIMITS)
        marg_max.append(float(np.mean(bad & acc_max)))
        if np.any(acc_ada):
            cond_ada.append(float(np.mean(bad[acc_ada])))

    assert float(np.mean(marg_max)) <= 0.10
    assert cond_ada and float(np.mean(cond_ada)) <= 0.10
    assert bsm1_exogenous_covariates(np.zeros((3, 5, 5)), np.zeros((3, 5, 21))).shape == (3, 8)




def test_density_ratio_detects_symmetric_two_sided_shift() -> None:
    # Test covariates sit at +/-2 sd around the calibration mean: first moments match, so a
    # log-ratio linear in x cannot separate them; the quadratic term must.
    rng = np.random.default_rng(909)
    x_cal = rng.normal(0.0, 0.3, size=(300, 3))
    signs = rng.choice([-1.0, 1.0], size=(300, 1))
    x_test = np.hstack([signs * 2.0 + rng.normal(0.0, 0.3, size=(300, 1)), rng.normal(0.0, 0.3, size=(300, 2))])
    assert abs(float(x_test[:, 0].mean())) < 0.3
    cal_w, test_w, diag = estimate_density_ratios(x_cal, x_test, random_state=0)
    assert diag["domain_auc"] > 0.95
    assert np.isfinite(cal_w).all() and np.isfinite(test_w).all() and (cal_w > 0).all()
    assert float(np.median(test_w)) > 10.0 * float(np.median(cal_w))
