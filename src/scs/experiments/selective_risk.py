"""Selective risk control under shift for BSM1 operational event refusal.

Compares marginal-risk and conditional-FAR abstention calibrators at target risk
``alpha`` and PAC confidence ``1 - delta`` without touching test labels:

1. ``bonferroni_split_conformal``: simultaneous Bonferroni split conformal
   (``alpha / C`` per effluent channel), controlling marginal joint risk
   ``P(bad_event & accept) <= alpha`` under exchangeability.
2. ``max_channel_conformal``: supremum simultaneous split conformal on
   ``E_i = max_j |M_{i,j} - M_hat_{i,j}| / s_{i,j}``, matching the exact finite-sample
   marginal guarantee ``P(bad_event & accept) <= alpha`` without ``C``-fold Bonferroni loss.
3. ``coverage_adaptive_conformal``: selective plug-in calibration over ``max_channel_conformal``
   choosing the largest ``alpha' = k / (n_cal + 1) <= alpha`` with
   ``alpha' <= alpha * cov_hat_test(alpha')`` (using unlabeled test coverage only) to target
   conditional FAR ``P(bad_event | accept) = marginal_risk / coverage <= alpha``.
4. ``weighted_split_conformal``: Tibshirani et al. (2019) covariate-shift weighted
   simultaneous split conformal with cross-fitted density ratios
   ``w(u, d) = p_test(u, d) / p_cal(u, d)`` from exogenous intervention/disturbance
   covariates only; automatically refuses out-of-support points when ``p_inf > alpha / C``.
5. ``rcps_marginal``: Bates et al. (2021) binary-event RCPS with exact Clopper-Pearson UCB.
6. ``ltt_conditional``: Angelopoulos et al. (2022) binary-event Learn-Then-Test (FSD /
   Bonferroni) with exact finite-sample Binomial p-values for conditional FAR.
7. ``weighted_ltt_conditional``: importance-weighted binary-event LTT using exact
   heterogeneous weighted Chernoff/Hoeffding finite-sample p-values.

Shapes:
- ``peaks``: ``(N, C)`` peak effluent values (``C = 5`` on BSM1)
- ``member_peaks``: ``(M, N, C)`` ensemble member peaks
- ``scores``: ``(N,)`` risk scores (lower = safer; accept if ``score <= lam``)
- ``bad``: ``(N,)`` boolean failure indicator
- ``features``: ``(N, D)`` observable pre-rollout covariates (no future states/labels)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scs.systems.bsm1 import FLOW_INDEX, effluent_measurements


def bsm1_exogenous_covariates(
    actions: np.ndarray,
    disturbances: np.ndarray,
) -> np.ndarray:
    """Extract exogenous intervention/disturbance covariates ``(N, 8)`` (actions + influent only).

    Features: aerated reactor KLa means (3), influent flow mean/max/std (3), influent COD & S_NH means (2).
    """
    act = np.asarray(actions, dtype=float)
    dist = np.asarray(disturbances, dtype=float)
    if act.ndim != 3 or dist.ndim != 3 or act.shape[0] != dist.shape[0]:
        raise ValueError("expected actions (N, T, Da) and disturbances (N, T, Dd) with matching N")
    kla_mean = act[:, :, 2:].mean(axis=1)  # (N, 3)
    flow = dist[:, :, FLOW_INDEX]  # (N, T)
    flow_stats = np.column_stack([flow.mean(axis=1), flow.max(axis=1), flow.std(axis=1)])  # (N, 3)
    influent_cod = dist[:, :, :7].sum(axis=-1).mean(axis=1)  # (N,)
    influent_snh = dist[:, :, 9].mean(axis=1)  # (N,)
    return np.column_stack([kla_mean, flow_stats, influent_cod, influent_snh])


def bsm1_observable_covariates(
    initial_states: np.ndarray,
    actions: np.ndarray,
    disturbances: np.ndarray,
) -> np.ndarray:
    """Extract observable scenario covariates ``(N, 13)`` strictly without future states or labels.

    First 8 columns are ``bsm1_exogenous_covariates(actions, disturbances)`` followed by the
    5 initial regulated effluent measurements at ``t = 0``.
    """
    s0 = np.asarray(initial_states, dtype=float)
    if s0.ndim != 2 or s0.shape[0] != np.asarray(actions).shape[0]:
        raise ValueError("initial_states must have shape (N, Ds) matching actions batch size")
    exog = bsm1_exogenous_covariates(actions, disturbances)
    init_eff = effluent_measurements(s0)  # (N, 5)
    return np.column_stack([exog, init_eff])


def kish_effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) == 0:
        raise ValueError("weights must be a non-empty 1D array")
    if np.any(~np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    s1 = float(np.sum(w))
    s2 = float(np.sum(w**2))
    return float((s1 * s1) / s2) if s2 > 0.0 else 0.0


def estimate_density_ratios(
    cal_features: np.ndarray,
    test_features: np.ndarray,
    *,
    reg_c: float = 1.0,
    clip_eps: float = 1e-3,
    n_folds: int = 5,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Cross-fitted likelihood ratio ``w(x) = p_test(x) / p_cal(x)`` via regularized logistic regression.

    Strictly unlabeled: uses only observable covariate arrays ``(N_cal, D)`` and ``(N_test, D)``.
    """
    x_cal = np.asarray(cal_features, dtype=float)
    x_test = np.asarray(test_features, dtype=float)
    if x_cal.ndim != 2 or x_test.ndim != 2 or x_cal.shape[1] != x_test.shape[1]:
        raise ValueError("cal_features and test_features must be 2D with matching feature dimension")
    n_cal, n_test = int(x_cal.shape[0]), int(x_test.shape[0])
    if n_cal < 2 or n_test < 2:
        raise ValueError("need at least 2 calibration and 2 test points")

    x_all = np.vstack([x_cal, x_test])
    y_dom = np.concatenate([np.zeros(n_cal, dtype=int), np.ones(n_test, dtype=int)])
    k = max(2, min(int(n_folds), n_cal, n_test))
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(random_state))

    oof_prob = np.empty(len(y_dom), dtype=float)
    for train_idx, val_idx in splitter.split(x_all, y_dom):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(reg_c), max_iter=500, random_state=int(random_state)),
        )
        clf.fit(x_all[train_idx], y_dom[train_idx])
        oof_prob[val_idx] = clf.predict_proba(x_all[val_idx])[:, 1]

    eps = float(clip_eps)
    probs = np.clip(oof_prob, eps, 1.0 - eps)
    # Bayes rule: p_test(x) / p_cal(x) = (N_cal / N_test) * P(D=1|x) / (1 - P(D=1|x)).
    prior_ratio = float(n_cal) / float(n_test)
    ratios = prior_ratio * (probs / (1.0 - probs))
    cal_w = ratios[:n_cal]
    test_w = ratios[n_cal:]

    ess = kish_effective_sample_size(cal_w)
    auc = float(roc_auc_score(y_dom, oof_prob))
    diag = {
        "domain_auc": auc,
        "kish_ess": ess,
        "ess_fraction": float(ess / n_cal),
        "max_cal_weight": float(np.max(cal_w)),
        "max_test_weight": float(np.max(test_w)),
        "mean_cal_weight": float(np.mean(cal_w)),
    }
    return cal_w, test_w, diag


def label_free_event_risk_score(
    cal_pred_peaks: np.ndarray,
    test_pred_peaks: np.ndarray,
    limits: np.ndarray,
    *,
    cal_finite: np.ndarray,
    test_finite: np.ndarray,
    cal_member_peaks: np.ndarray | None = None,
    test_member_peaks: np.ndarray | None = None,
    channel_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label-free event risk scores (lower = safer; non-finite -> ``+inf``) and per-channel scales.

    Uses zero calibration ground-truth labels so calibration ``(score_i, bad_i)`` pairs remain
    free of post-selection bias for finite-sample RCPS / LTT guarantees.

    Returns ``(cal_scores, test_scores, cal_scale, test_scale)``.
    """
    cal_pred = np.asarray(cal_pred_peaks, dtype=float)
    test_pred = np.asarray(test_pred_peaks, dtype=float)
    lim = np.asarray(limits, dtype=float)
    cal_ok = np.asarray(cal_finite, dtype=bool)
    test_ok = np.asarray(test_finite, dtype=bool)
    if not np.any(cal_ok):
        raise RuntimeError("no finite calibration predictions")

    if cal_member_peaks is not None and test_member_peaks is not None:
        cal_spread = np.std(np.asarray(cal_member_peaks, dtype=float), axis=0)
        test_spread = np.std(np.asarray(test_member_peaks, dtype=float), axis=0)
        spread_floor = np.maximum(0.05 * np.median(cal_spread[cal_ok], axis=0), 1e-6)
        cal_scale = cal_spread + spread_floor[None, :]
        test_scale = test_spread + spread_floor[None, :]
    else:
        base_scale = (
            np.maximum(np.asarray(channel_scales, dtype=float), 1e-6)
            if channel_scales is not None
            else np.maximum(lim, 1e-6)
        )
        cal_scale = np.broadcast_to(base_scale[None, :], cal_pred.shape).copy()
        test_scale = np.broadcast_to(base_scale[None, :], test_pred.shape).copy()

    cal_ratio = np.abs(cal_pred - lim[None, :]) / np.maximum(cal_scale, 1e-12)
    test_ratio = np.abs(test_pred - lim[None, :]) / np.maximum(test_scale, 1e-12)
    cal_scores = np.where(cal_ok, -np.min(cal_ratio, axis=-1), np.inf)
    test_scores = np.where(test_ok, -np.min(test_ratio, axis=-1), np.inf)
    cal_scores = np.where(np.isfinite(cal_scores), cal_scores, np.inf)
    test_scores = np.where(np.isfinite(test_scores), test_scores, np.inf)
    return cal_scores, test_scores, cal_scale, test_scale


def weighted_split_conformal_quantiles(
    cal_residuals: np.ndarray,
    cal_weights: np.ndarray,
    test_weights: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Tibshirani et al. (2019) weighted split-conformal ``(1 - alpha)`` quantiles.

    Shapes:
    - ``cal_residuals``: ``(N_cal, C)``
    - ``cal_weights``: ``(N_cal,)``
    - ``test_weights``: ``(N_test,)``
    Returns ``(quantiles, p_inf)`` with shapes ``(N_test, C)`` and ``(N_test,)``.
    """
    r = np.asarray(cal_residuals, dtype=float)
    w_cal = np.asarray(cal_weights, dtype=float)
    w_test = np.asarray(test_weights, dtype=float)
    if r.ndim != 2 or len(r) == 0:
        raise ValueError("cal_residuals must have shape (n_cal, n_channels) with n_cal > 0")
    if w_cal.shape != (r.shape[0],) or w_test.ndim != 1:
        raise ValueError("weight shapes must match calibration and test counts")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if np.any(w_cal <= 0.0) or np.any(w_test <= 0.0) or not (np.isfinite(w_cal).all() and np.isfinite(w_test).all()):
        raise ValueError("weights must be strictly positive and finite")

    n_cal, n_ch = r.shape
    n_test = len(w_test)
    sum_w = float(np.sum(w_cal))
    total_w = sum_w + w_test  # (N_test,)
    p_inf = w_test / total_w
    target = (1.0 - float(alpha)) * total_w  # (N_test,)

    r_clean = np.where(np.isfinite(r), r, np.inf)
    quantiles = np.empty((n_test, n_ch), dtype=float)
    for ch in range(n_ch):
        order = np.argsort(r_clean[:, ch], kind="mergesort")
        r_sorted = r_clean[order, ch]
        cum_w = np.cumsum(w_cal[order])
        # Exact weighted quantile of sum_i p_i(x) delta_{R_i} + p_inf(x) delta_{+inf}.
        idx = np.searchsorted(cum_w, target, side="left")
        q_ch = np.full(n_test, np.inf, dtype=float)
        in_support = idx < n_cal
        if np.any(in_support):
            q_ch[in_support] = np.maximum(r_sorted[idx[in_support]], 1e-6)
        quantiles[:, ch] = q_ch
    return quantiles, p_inf


def weighted_split_conformal_accept(
    cal_true_peaks: np.ndarray,
    cal_pred_peaks: np.ndarray,
    test_pred_peaks: np.ndarray,
    limits: np.ndarray,
    *,
    cal_finite: np.ndarray,
    test_finite: np.ndarray,
    cal_scale: np.ndarray,
    test_scale: np.ndarray,
    cal_weights: np.ndarray,
    test_weights: np.ndarray,
    alpha: float = 0.10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Simultaneous Bonferroni weighted split-conformal abstention (``alpha / C`` per channel)."""
    cal_ok = np.asarray(cal_finite, dtype=bool)
    test_ok = np.asarray(test_finite, dtype=bool)
    if not np.any(cal_ok):
        raise RuntimeError("no finite calibration predictions")
    lim = np.asarray(limits, dtype=float)
    n_ch = int(len(lim))
    alpha_ch = float(alpha) / float(n_ch)

    cal_err = np.abs(np.asarray(cal_pred_peaks, dtype=float)[cal_ok] - np.asarray(cal_true_peaks, dtype=float)[cal_ok])
    cal_res = cal_err / np.maximum(np.asarray(cal_scale, dtype=float)[cal_ok], 1e-12)
    q_mat, p_inf = weighted_split_conformal_quantiles(
        cal_res,
        np.asarray(cal_weights, dtype=float)[cal_ok],
        np.asarray(test_weights, dtype=float),
        alpha=alpha_ch,
    )
    abs_margin = np.abs(np.asarray(test_pred_peaks, dtype=float) - lim[None, :])
    half_width = q_mat * np.asarray(test_scale, dtype=float)
    accept = test_ok & np.all(np.isfinite(half_width), axis=-1) & np.all(abs_margin > half_width, axis=-1)
    return accept, {
        "alpha": float(alpha),
        "alpha_per_channel": alpha_ch,
        "ood_refused_fraction": float(np.mean(p_inf > alpha_ch)),
        "p_inf": p_inf,
    }


def max_channel_conformal_accept(
    cal_true_peaks: np.ndarray,
    cal_pred_peaks: np.ndarray,
    test_pred_peaks: np.ndarray,
    limits: np.ndarray,
    *,
    cal_finite: np.ndarray,
    test_finite: np.ndarray,
    cal_scale: np.ndarray,
    test_scale: np.ndarray,
    alpha: float = 0.10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Supremum simultaneous split conformal on ``E_i = max_j |M_{i,j} - M_hat_{i,j}| / s_{i,j}``.

    Guarantees ``P(bad_event & accept) <= alpha`` under residual exchangeability across all ``C``
    effluent channels simultaneously without ``C``-fold Bonferroni conservatism.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    cal_ok = np.asarray(cal_finite, dtype=bool)
    test_ok = np.asarray(test_finite, dtype=bool)
    if not np.any(cal_ok):
        raise RuntimeError("no finite calibration predictions")
    lim = np.asarray(limits, dtype=float)
    cal_err = np.abs(np.asarray(cal_pred_peaks, dtype=float)[cal_ok] - np.asarray(cal_true_peaks, dtype=float)[cal_ok])
    cal_max = np.max(cal_err / np.maximum(np.asarray(cal_scale, dtype=float)[cal_ok], 1e-12), axis=-1)
    n_cal = int(len(cal_max))
    rank = int(math.ceil((n_cal + 1) * (1.0 - float(alpha))))
    if rank > n_cal:
        q = float("inf")
    else:
        ordered = np.sort(np.where(np.isfinite(cal_max), cal_max, np.inf))
        q = float(max(ordered[rank - 1], 1e-6))

    test_ratio = np.min(
        np.abs(np.asarray(test_pred_peaks, dtype=float) - lim[None, :])
        / np.maximum(np.asarray(test_scale, dtype=float), 1e-12),
        axis=-1,
    )
    accept = test_ok & np.isfinite(test_ratio) & (test_ratio > q)
    return accept, {"alpha": float(alpha), "conformal_q_max": q, "n_cal": n_cal}


def coverage_adaptive_conformal_accept(
    cal_true_peaks: np.ndarray,
    cal_pred_peaks: np.ndarray,
    test_pred_peaks: np.ndarray,
    limits: np.ndarray,
    *,
    cal_finite: np.ndarray,
    test_finite: np.ndarray,
    cal_scale: np.ndarray,
    test_scale: np.ndarray,
    alpha: float = 0.10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Coverage-adaptive selective conformal calibration targeting conditional FAR ``<= alpha``.

    Scans exact finite-sample supremum conformal ranks ``alpha' = k / (n_cal + 1) <= alpha`` from
    loosest to strictest and picks the largest ``alpha'`` whose unlabeled test acceptance rate
    satisfies ``alpha' <= alpha * cov_hat_test(alpha')`` (so ``marginal_risk / coverage <= alpha``
    when residual exchangeability holds). Abstains completely if no rank satisfies the ratio bound.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    cal_ok = np.asarray(cal_finite, dtype=bool)
    test_ok = np.asarray(test_finite, dtype=bool)
    if not np.any(cal_ok):
        raise RuntimeError("no finite calibration predictions")
    lim = np.asarray(limits, dtype=float)
    cal_err = np.abs(np.asarray(cal_pred_peaks, dtype=float)[cal_ok] - np.asarray(cal_true_peaks, dtype=float)[cal_ok])
    cal_max = np.max(cal_err / np.maximum(np.asarray(cal_scale, dtype=float)[cal_ok], 1e-12), axis=-1)
    ordered = np.sort(np.where(np.isfinite(cal_max), cal_max, np.inf))
    n_cal = int(len(ordered))

    test_ratio = np.min(
        np.abs(np.asarray(test_pred_peaks, dtype=float) - lim[None, :])
        / np.maximum(np.asarray(test_scale, dtype=float), 1e-12),
        axis=-1,
    )
    finite_ratio = test_ok & np.isfinite(test_ratio)

    best_accept = np.zeros(len(test_ok), dtype=bool)
    best_alpha_eff = 0.0
    best_q = float("inf")
    max_k = int(math.floor(float(alpha) * (n_cal + 1)))
    for k in range(max_k, 0, -1):
        alpha_eff = float(k) / float(n_cal + 1)
        rank = n_cal + 1 - k  # ceil((n_cal + 1) * (1 - k / (n_cal + 1))) == n_cal + 1 - k
        q = float(max(ordered[rank - 1], 1e-6))
        acc = finite_ratio & (test_ratio > q)
        cov = float(np.mean(acc))
        if cov > 0.0 and alpha_eff <= float(alpha) * cov + 1e-12:
            best_accept = acc
            best_alpha_eff = alpha_eff
            best_q = q
            break

    return best_accept, {
        "alpha": float(alpha),
        "alpha_eff": best_alpha_eff,
        "conformal_q_max": best_q,
        "n_cal": n_cal,
    }


def clopper_pearson_ucb(n_bad: int, n_total: int, delta: float) -> float:
    """Exact finite-sample ``(1 - delta)`` upper confidence bound for ``Binomial(n_total, p)``."""
    if n_total <= 0:
        return 1.0
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1)")
    if n_bad >= n_total:
        return 1.0
    if n_bad < 0:
        raise ValueError("n_bad must be nonnegative")
    return float(beta_dist.ppf(1.0 - float(delta), n_bad + 1, n_total - n_bad))


def rcps_marginal_risk(
    cal_scores: np.ndarray,
    cal_bad: np.ndarray,
    *,
    alpha: float = 0.10,
    delta: float = 0.10,
) -> tuple[float, dict[str, Any]]:
    """Bates et al. (2021) RCPS threshold for monotone marginal risk ``P(bad & score <= lam) <= alpha``.

    Returns ``(lam_hat, meta)`` where ``accept = (scores <= lam_hat)``.
    """
    scores = np.asarray(cal_scores, dtype=float)
    bad = np.asarray(cal_bad, dtype=bool)
    if scores.ndim != 1 or bad.shape != scores.shape or len(scores) == 0:
        raise ValueError("cal_scores and cal_bad must be matching non-empty 1D arrays")
    n = len(scores)
    finite_unique = np.unique(scores[np.isfinite(scores)])
    lam_hat = -np.inf
    chosen_b = 0
    chosen_ucb = clopper_pearson_ucb(0, n, delta)
    for lam in finite_unique:
        acc = scores <= lam
        b = int(np.sum(bad & acc))
        ucb = clopper_pearson_ucb(b, n, delta)
        if ucb <= float(alpha):
            lam_hat = float(lam)
            chosen_b = b
            chosen_ucb = ucb
        else:
            # Marginal risk is monotone non-decreasing in lam; once UCB exceeds alpha, stop.
            break
    return lam_hat, {
        "alpha": float(alpha),
        "delta": float(delta),
        "lam_hat": lam_hat,
        "cal_bad_accepted": chosen_b,
        "cal_n": n,
        "cal_ucb": chosen_ucb,
    }


def _candidate_thresholds_from_scores(
    cal_scores: np.ndarray,
    k_min: int,
    n_grid: int,
) -> np.ndarray:
    """Build ascending candidate thresholds strictly from ``cal_scores`` (never reading labels)."""
    finite_scores = np.sort(cal_scores[np.isfinite(cal_scores)])
    n_fin = len(finite_scores)
    if n_fin < k_min or k_min <= 0:
        return np.array([], dtype=float)
    counts = np.unique(np.round(np.linspace(k_min, n_fin, max(1, int(n_grid)))).astype(int))
    raw_lams = np.array([finite_scores[c - 1] for c in counts], dtype=float)
    return np.unique(raw_lams)


def ltt_conditional_far(
    cal_scores: np.ndarray,
    cal_bad: np.ndarray,
    *,
    alpha: float = 0.10,
    delta: float = 0.10,
    procedure: str = "fsd",
    n_grid: int = 25,
) -> tuple[float, dict[str, Any]]:
    """Learn-Then-Test (Angelopoulos et al. 2022) for non-monotone conditional FAR ``P(bad | accept) <= alpha``.

    Uses exact finite-sample Binomial p-values conditional on the accepted set size ``k(lam)``:
    ``p(lam) = P_{B ~ Bin(k, alpha)}(B <= b(lam))``. Candidate thresholds and testing order are
    determined strictly from ``cal_scores`` (independent of ``cal_bad``).
    """
    scores = np.asarray(cal_scores, dtype=float)
    bad = np.asarray(cal_bad, dtype=bool)
    if scores.ndim != 1 or bad.shape != scores.shape or len(scores) == 0:
        raise ValueError("cal_scores and cal_bad must be matching non-empty 1D arrays")
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1)")
    if procedure not in {"fsd", "bonferroni"}:
        raise ValueError(f"unsupported LTT procedure: {procedure}")

    # Smallest accepted count where B=0 can reject H_lam at the per-test level.
    if procedure == "fsd":
        k_min = int(math.ceil(math.log(float(delta)) / math.log(1.0 - float(alpha))))
        lams = _candidate_thresholds_from_scores(scores, k_min=k_min, n_grid=n_grid)
        level = float(delta)
    else:
        # Build grid using nominal Bonferroni level over n_grid points, then adjust to actual grid size.
        k_min = int(math.ceil(math.log(float(delta) / max(int(n_grid), 1)) / math.log(1.0 - float(alpha))))
        lams = _candidate_thresholds_from_scores(scores, k_min=k_min, n_grid=n_grid)
        level = float(delta) / max(len(lams), 1)

    lam_hat = -np.inf
    rejected_count = 0
    chosen_k = 0
    chosen_b = 0
    chosen_p = 1.0
    for lam in lams:
        acc = scores <= lam
        k = int(np.sum(acc))
        b = int(np.sum(bad & acc))
        pval = 1.0 if k == 0 else float(binom.cdf(b, k, float(alpha)))
        if pval <= level:
            lam_hat = float(lam)
            rejected_count += 1
            chosen_k = k
            chosen_b = b
            chosen_p = pval
        elif procedure == "fsd":
            break

    return lam_hat, {
        "alpha": float(alpha),
        "delta": float(delta),
        "procedure": procedure,
        "lam_hat": lam_hat,
        "grid_size": int(len(lams)),
        "rejected_count": rejected_count,
        "cal_accepted": chosen_k,
        "cal_bad_accepted": chosen_b,
        "cal_pvalue": chosen_p,
    }


def weighted_bernoulli_pvalue(
    weights: np.ndarray,
    bad: np.ndarray,
    alpha: float,
) -> tuple[float, float, float]:
    """Exact finite-sample upper p-value for ``H: sum_i w_norm_i E[Y_i] >= alpha`` over independent ``Y_i in {0, 1}``.

    Combines:
    - Heterogeneous weighted Chernoff bound: ``exp(-(alpha - r_hat + r_hat * log(r_hat / alpha)) / w_max)``,
      valid for arbitrary heterogeneous ``p_i in [0, 1]`` with ``sum w_norm_i p_i >= alpha``.
    - Weighted Hoeffding bound: ``exp(-2 * k_eff * (alpha - r_hat)^2)``.

    Returns ``(pvalue, weighted_far, kish_ess)``.
    """
    w = np.asarray(weights, dtype=float)
    y = np.asarray(bad, dtype=float)
    if w.ndim != 1 or y.shape != w.shape:
        raise ValueError("weights and bad must be matching 1D arrays")
    if len(w) == 0:
        return 1.0, float("nan"), 0.0
    sum_w = float(np.sum(w))
    if sum_w <= 0.0:
        return 1.0, float("nan"), 0.0
    wn = w / sum_w
    r_hat = float(np.sum(wn * y))
    k_eff = float(1.0 / np.sum(wn**2))
    w_max = float(np.max(wn))
    if r_hat >= float(alpha):
        return 1.0, r_hat, k_eff

    # Concavity of 1 - exp(-u) on [0, theta * w_max] yields exact heterogeneous Chernoff tail.
    kl_term = float(alpha) - r_hat + (r_hat * math.log(r_hat / float(alpha)) if r_hat > 0.0 else 0.0)
    p_chernoff = math.exp(-kl_term / max(w_max, 1e-12))
    p_hoeffding = math.exp(-2.0 * k_eff * ((float(alpha) - r_hat) ** 2))
    return float(min(1.0, p_chernoff, p_hoeffding)), r_hat, k_eff


def weighted_ltt_conditional_far(
    cal_scores: np.ndarray,
    cal_bad: np.ndarray,
    cal_weights: np.ndarray,
    *,
    alpha: float = 0.10,
    delta: float = 0.10,
    procedure: str = "fsd",
    n_grid: int = 25,
) -> tuple[float, dict[str, Any]]:
    """Importance-weighted LTT targeting conditional FAR ``P_test(bad | accept) <= alpha`` under covariate shift.

    Candidate thresholds and feasibility screening read only ``(cal_scores, cal_weights)`` — never ``cal_bad``.
    """
    scores = np.asarray(cal_scores, dtype=float)
    bad = np.asarray(cal_bad, dtype=bool)
    weights = np.asarray(cal_weights, dtype=float)
    if scores.ndim != 1 or bad.shape != scores.shape or weights.shape != scores.shape or len(scores) == 0:
        raise ValueError("cal_scores, cal_bad, and cal_weights must be matching non-empty 1D arrays")
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1)")
    if procedure not in {"fsd", "bonferroni"}:
        raise ValueError(f"unsupported weighted LTT procedure: {procedure}")

    # Screen feasible thresholds purely from (cal_scores, cal_weights) where r_hat = 0 can reject.
    finite_unique = np.unique(scores[np.isfinite(scores)])
    target_level = float(delta) if procedure == "fsd" else float(delta) / max(int(n_grid), 1)
    feasible: list[float] = []
    for lam in finite_unique:
        acc = scores <= lam
        w_acc = weights[acc]
        if len(w_acc) == 0:
            continue
        p_zero, _, _ = weighted_bernoulli_pvalue(w_acc, np.zeros(len(w_acc), dtype=bool), alpha=alpha)
        if p_zero <= target_level:
            feasible.append(float(lam))

    if feasible:
        idx = np.unique(np.round(np.linspace(0, len(feasible) - 1, max(1, int(n_grid)))).astype(int))
        lams = np.array([feasible[i] for i in idx], dtype=float)
    else:
        lams = np.array([], dtype=float)

    level = float(delta) if procedure == "fsd" else float(delta) / max(len(lams), 1)
    lam_hat = -np.inf
    rejected_count = 0
    chosen_k = 0
    chosen_ess = 0.0
    chosen_wfar = float("nan")
    chosen_p = 1.0

    for lam in lams:
        acc = scores <= lam
        pval, wfar, ess = weighted_bernoulli_pvalue(weights[acc], bad[acc], alpha=alpha)
        if pval <= level:
            lam_hat = float(lam)
            rejected_count += 1
            chosen_k = int(np.sum(acc))
            chosen_ess = ess
            chosen_wfar = wfar
            chosen_p = pval
        elif procedure == "fsd":
            break

    return lam_hat, {
        "alpha": float(alpha),
        "delta": float(delta),
        "procedure": procedure,
        "lam_hat": lam_hat,
        "grid_size": int(len(lams)),
        "rejected_count": rejected_count,
        "cal_accepted": chosen_k,
        "cal_accepted_ess": chosen_ess,
        "cal_weighted_far": chosen_wfar,
        "cal_pvalue": chosen_p,
    }
