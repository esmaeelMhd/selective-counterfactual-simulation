"""Post-freeze exploratory diagnostic: target-aligned event refusal on BSM1 Stage B.

Evaluates four event-aware refusal scores on the exact same 10 Stage B seeds
(``0-9``), cached BSM1 splits, and eligible models (``lstm_world``,
``ensemble_lstm``) without modifying the frozen confirmatory protocol or outputs.

Shapes:
- ``states``: ``(N, T + 1, 136)`` or ensemble ``(M, N, T + 1, 136)``
- ``peaks``: ``(N, 5)`` peak predicted/true effluent over ``(s_nh, total_n, cod, tss, bod5)``
- ``limits``: ``(5,)`` BSM1 effluent compliance thresholds

Judges (higher score = refuse first; non-finite rollouts map to ``+inf``):
- ``event_margin_only``: ``-min_j |M_hat_j - L_j| / rmse_cal_j``
- ``effluent_uncertainty_only`` (ensemble): ``max_j std_m(M_hat_{m,j}) / L_j``
- ``event_vote_entropy`` (ensemble): ``max_j H(mean_m 1[M_hat_{m,j} > L_j])``
- ``conformal_event_margin``: simultaneous Bonferroni studentized split-conformal margin
  ``-min_j |M_hat_j - L_j| / (q_{j,1-a/C} * s_j)``, guaranteeing marginal joint risk
  ``P(bad_event & accept) <= a`` under exchangeability (not conditional FAR ``P(bad_event | accept)``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scs.experiments.registry import load_event_config, make_model_for_config, split_role
from scs.experiments.v3 import (
    _fit_models_across_seeds_parallel,
    _relative_margin,
    _sanitize_risk_scores,
    _tie_aware_risk_curve,
    bootstrap_interval,
    load_v3_config,
    run_metadata,
)
from scs.models.base import predict_rollouts_compat
from scs.parallel import resolve_workers
from scs.systems.bsm1 import (
    EFFLUENT_OFFSET,
    MEASURED_NAMES,
    REACTOR_WIDTH,
    STATE_DIM,
    _FP,
    _IXB,
    _IXP,
    generate_bsm1_pretest_stage_dataset,
    generate_bsm1_test_stage_dataset,
    hydraulic_projection,
)

ELIGIBLE_MODELS = ("lstm_world", "ensemble_lstm")
EVENT_AWARE_JUDGES = (
    "event_margin_only",
    "effluent_uncertainty_only",
    "event_vote_entropy",
    "conformal_event_margin",
)


def effluent_limits_vector(event_config: dict[str, Any]) -> np.ndarray:
    thresholds = event_config["bsm1"]["thresholds"]
    return np.array([float(thresholds[name]) for name in MEASURED_NAMES], dtype=float)


def effluent_peaks(states: np.ndarray) -> np.ndarray:
    """Vectorized peak effluent measurements over time: ``(..., T, 136) -> (..., 5)``."""
    values = np.asarray(states, dtype=float)
    if values.ndim < 2 or values.shape[-1] != STATE_DIM:
        raise ValueError(f"states must end with shape (time, {STATE_DIM}), got {values.shape}")
    eff = values[..., EFFLUENT_OFFSET : EFFLUENT_OFFSET + REACTOR_WIDTH]
    s_nh = eff[..., 9]
    total_n = (
        eff[..., 9]
        + eff[..., 10]
        + eff[..., 11]
        + _IXB * (eff[..., 4] + eff[..., 5])
        + _IXP * (eff[..., 6] + eff[..., 2])
        + eff[..., 8]
    )
    cod = eff[..., 0] + eff[..., 1] + eff[..., 2] + eff[..., 3] + eff[..., 4] + eff[..., 5] + eff[..., 6]
    tss = 0.75 * (eff[..., 2] + eff[..., 3] + eff[..., 4] + eff[..., 5] + eff[..., 6])
    bod5 = 0.25 * (eff[..., 1] + eff[..., 3] + (1.0 - _FP) * (eff[..., 4] + eff[..., 5]))
    measured = np.stack([s_nh, total_n, cod, tss, bod5], axis=-1)
    return np.max(measured, axis=-2)


def bad_event_from_peaks(
    true_peaks: np.ndarray,
    pred_peaks: np.ndarray,
    limits: np.ndarray,
    finite_mask: np.ndarray | None = None,
    directions: np.ndarray | None = None,
) -> np.ndarray:
    """Per-scenario mismatch on any safety channel; ``directions`` = +1 (max > L) or -1 (min < L)."""
    t_vals = np.asarray(true_peaks, dtype=float)
    p_vals = np.asarray(pred_peaks, dtype=float)
    lim = np.asarray(limits, dtype=float)
    if directions is None:
        true_flags = t_vals > lim[None, :]
        pred_flags = p_vals > lim[None, :]
    else:
        dirs = np.asarray(directions, dtype=float)
        true_flags = dirs[None, :] * (t_vals - lim[None, :]) > 0.0
        pred_flags = dirs[None, :] * (p_vals - lim[None, :]) > 0.0
    mismatch = np.any(true_flags != pred_flags, axis=-1)
    if finite_mask is not None:
        mismatch = mismatch | (~np.asarray(finite_mask, dtype=bool))
    return mismatch


def binary_entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    out = np.zeros_like(p, dtype=float)
    mid = (p > 0.0) & (p < 1.0)
    pm = p[mid]
    out[mid] = -(pm * np.log(pm) + (1.0 - pm) * np.log(1.0 - pm))
    return out


def split_conformal_quantile(residuals: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    """Finite-sample split-conformal ``(1 - alpha)`` quantile per channel: ``(N_cal, C) -> (C,)``."""
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 2 or len(r) == 0:
        raise ValueError("residuals must have shape (n_cal, n_channels) with n_cal > 0")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    n = r.shape[0]
    rank = min(int(math.ceil((n + 1) * (1.0 - alpha))), n)
    ordered = np.sort(np.where(np.isfinite(r), r, np.inf), axis=0)
    return np.maximum(ordered[rank - 1], 1e-6)


def compute_event_aware_scores(
    cal_true_peaks: np.ndarray,
    cal_pred_peaks: np.ndarray,
    test_pred_peaks: np.ndarray,
    limits: np.ndarray,
    *,
    cal_finite: np.ndarray,
    test_finite: np.ndarray,
    cal_member_peaks: np.ndarray | None = None,
    test_member_peaks: np.ndarray | None = None,
    alpha: float = 0.10,
    directions: np.ndarray | None = None,
    channel_scales: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit calibration scales/quantiles on calibration peaks only and score test scenarios."""
    cal_ok = np.asarray(cal_finite, dtype=bool)
    if not np.any(cal_ok):
        raise RuntimeError("no finite calibration predictions")
    cal_err = np.abs(cal_pred_peaks[cal_ok] - cal_true_peaks[cal_ok])
    cal_rmse = np.maximum(np.sqrt(np.mean(cal_err**2, axis=0)), 1e-6)

    test_ok = np.asarray(test_finite, dtype=bool)
    abs_margin = np.abs(test_pred_peaks - limits[None, :])
    margin_score = -np.min(abs_margin / cal_rmse[None, :], axis=-1)
    margin_score = np.where(test_ok, margin_score, np.inf)

    scores: dict[str, np.ndarray] = {"event_margin_only": _sanitize_risk_scores(margin_score)}

    if cal_member_peaks is not None and test_member_peaks is not None:
        cal_spread = np.std(cal_member_peaks, axis=0)
        test_spread = np.std(test_member_peaks, axis=0)
        scale_denom = (
            np.maximum(np.asarray(channel_scales, dtype=float), 1e-6)
            if channel_scales is not None
            else np.maximum(np.abs(limits), 1e-6)
        )
        eff_unc = np.max(test_spread / scale_denom[None, :], axis=-1)
        scores["effluent_uncertainty_only"] = _sanitize_risk_scores(np.where(test_ok, eff_unc, np.inf))

        if directions is None:
            votes = (test_member_peaks > limits[None, None, :]).mean(axis=0)
        else:
            dirs = np.asarray(directions, dtype=float)
            votes = (dirs[None, None, :] * (test_member_peaks - limits[None, None, :]) > 0.0).mean(axis=0)
        vote_ent = np.max(binary_entropy(votes), axis=-1)
        scores["event_vote_entropy"] = _sanitize_risk_scores(np.where(test_ok, vote_ent, np.inf))

        # Small floor relative to calibration spread avoids division blowup on near-constant channels.
        spread_floor = np.maximum(0.05 * np.median(cal_spread[cal_ok], axis=0), 1e-6)
        cal_scale = cal_spread[cal_ok] + spread_floor[None, :]
        test_scale = test_spread + spread_floor[None, :]
    else:
        cal_scale = np.ones_like(cal_err)
        test_scale = np.ones_like(test_pred_peaks)

    # Simultaneous Bonferroni correction across the C=len(limits) channels guarantees
    # P(exists j: |M_j - M_hat_j| > q_{j,1-alpha/C} * s_j) <= alpha under exchangeability,
    # hence marginal false-accept risk P(bad_event & accept) <= alpha.
    n_channels = int(len(limits))
    alpha_channel = float(alpha) / float(n_channels)
    q_cal = split_conformal_quantile(cal_err / cal_scale, alpha=alpha_channel)
    half_width = q_cal[None, :] * test_scale
    conformal_ratio = abs_margin / np.maximum(half_width, 1e-12)
    min_ratio = np.where(test_ok, np.min(conformal_ratio, axis=-1), -np.inf)
    scores["conformal_event_margin"] = _sanitize_risk_scores(-min_ratio)

    conformal_accept = test_ok & (min_ratio > 1.0)
    meta = {
        "alpha": float(alpha),
        "alpha_per_channel": alpha_channel,
        "conformal_method": "bonferroni_simultaneous",
        "cal_rmse": cal_rmse.tolist(),
        "conformal_q": q_cal.tolist(),
        "conformal_accept": conformal_accept,
    }
    return scores, meta


def _rollout_peaks(model: Any, batch: Any) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Predict batch rollouts once, returning mean peaks, optional member peaks, and finite mask."""
    initial = batch.states[:, 0, :]
    project = hydraulic_projection(batch.disturbances)
    members = getattr(model, "members", None)
    if members:
        member_preds = np.stack(
            [
                predict_rollouts_compat(
                    member,
                    initial,
                    batch.actions,
                    batch.disturbances,
                    history=batch.measured_history,
                    project=project,
                )
                for member in members
            ],
            axis=0,
        )
        mean_pred = np.mean(member_preds, axis=0)
        finite = np.isfinite(mean_pred).all(axis=(1, 2)) & np.isfinite(member_preds).all(axis=(0, 2, 3))
        return effluent_peaks(mean_pred), effluent_peaks(member_preds), finite
    pred = predict_rollouts_compat(
        model,
        initial,
        batch.actions,
        batch.disturbances,
        history=batch.measured_history,
        project=project,
    )
    finite = np.isfinite(pred).all(axis=(1, 2))
    return effluent_peaks(pred), None, finite


def run_stage_b_event_aware_diagnostic(
    config_path: str | Path = "configs/v3/stage_b.yaml",
    stage_b_results_csv: str | Path = "results/v3/stage_b/stage_b_results.csv",
    output_dir: str | Path = "results/v3/stage_b_event_aware",
    workers: int = 0,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit eligible Stage B models on cached BSM1 splits and score target-aligned event refusal."""
    config = load_v3_config(config_path)
    event_config = load_event_config(config["event_config"])
    limits = effluent_limits_vector(event_config)
    stage_b = pd.read_csv(Path(stage_b_results_csv))
    run_meta = run_metadata()
    stage_b_git_commit = str(stage_b["git_commit"].iloc[0]) if "git_commit" in stage_b.columns and not stage_b.empty else ""
    stage_b_protocol_sha256 = (
        str(stage_b["protocol_sha256"].iloc[0])
        if "protocol_sha256" in stage_b.columns and not stage_b.empty
        else str(run_meta["protocol_sha256"])
    )
    coverages = [float(c) for c in config["primary_coverages"]] + [
        float(c) for c in config.get("descriptive_coverages", [])
    ]
    primary_coverages = [float(c) for c in config["primary_coverages"]]
    effective_workers = resolve_workers(workers)
    cache_root = Path(str(config["data"]["cache_dir"]))

    runtime = dict(config.get("model_runtime", {}))
    runtime.setdefault("ensemble_seed_offset", 101)
    model_config = {**config, "model_runtime": runtime}

    models_by_seed: dict[int, dict[str, Any]] = {}
    train_paths: dict[int, str] = {}
    state_dims: dict[int, int] = {}
    pretests: dict[int, dict[str, Any]] = {}
    for seed in config["seeds"]:
        seed_int = int(seed)
        pretest = generate_bsm1_pretest_stage_dataset(config, seed_int, workers=effective_workers)
        pretests[seed_int] = pretest
        cached_train = cache_root / f"seed_{seed_int}" / "pretest" / "model_train.npz"
        if not cached_train.is_file():
            raise FileNotFoundError(f"missing cached Stage B train split: {cached_train}")
        train_paths[seed_int] = str(cached_train)
        state_dims[seed_int] = int(pretest["model_train"].states.shape[-1])
        models_by_seed[seed_int] = {
            model_id: make_model_for_config(model_id, seed_int, model_config, system_id="bsm1")
            for model_id in ELIGIBLE_MODELS
        }

    if effective_workers <= 1:
        for seed_int, models in models_by_seed.items():
            for model in models.values():
                model.fit(pretests[seed_int]["model_train"])
    else:
        _fit_models_across_seeds_parallel(
            "B-event-aware",
            "bsm1",
            models_by_seed,
            train_paths,
            state_dims,
            workers=effective_workers,
        )

    rows: list[dict[str, Any]] = []
    conformal_rows: list[dict[str, Any]] = []
    for seed in config["seeds"]:
        seed_int = int(seed)
        cal_batches = {k: v for k, v in pretests[seed_int].items() if split_role(k) == "judge_calibration"}
        test_batches = generate_bsm1_test_stage_dataset(config, seed_int, workers=effective_workers)
        cal_split_names = sorted(cal_batches)
        test_split_names = sorted(test_batches)

        cal_true_peaks = np.concatenate([effluent_peaks(cal_batches[s].states) for s in cal_split_names], axis=0)
        test_true_peaks = np.concatenate([effluent_peaks(test_batches[s].states) for s in test_split_names], axis=0)
        test_split_labels = np.concatenate(
            [np.full(test_batches[s].n_trajectories, s, dtype=object) for s in test_split_names], axis=0
        )

        for model_id in ELIGIBLE_MODELS:
            model = models_by_seed[seed_int][model_id]
            cal_parts = [_rollout_peaks(model, cal_batches[s]) for s in cal_split_names]
            test_parts = [_rollout_peaks(model, test_batches[s]) for s in test_split_names]

            cal_pred = np.concatenate([p[0] for p in cal_parts], axis=0)
            cal_fin = np.concatenate([p[2] for p in cal_parts], axis=0)
            test_pred = np.concatenate([p[0] for p in test_parts], axis=0)
            test_fin = np.concatenate([p[2] for p in test_parts], axis=0)

            has_members = cal_parts[0][1] is not None
            cal_mem = np.concatenate([p[1] for p in cal_parts], axis=1) if has_members else None
            test_mem = np.concatenate([p[1] for p in test_parts], axis=1) if has_members else None

            bad_event = bad_event_from_peaks(test_true_peaks, test_pred, limits, finite_mask=test_fin)
            bad_share = float(np.mean(bad_event))

            # Verify agreement with frozen Stage B random baseline & bad_share on the same seed/model.
            ref_sub = stage_b[
                (stage_b["seed"] == seed_int)
                & (stage_b["model_id"] == model_id)
                & (stage_b["badness_target"] == "bad_event")
                & (stage_b["judge_id"] == "random_baseline")
            ]
            random_far_by_cov = {
                round(float(r.coverage), 4): float(r.false_accept_rate) for r in ref_sub.itertuples(index=False)
            }
            ref_bad_share = float(ref_sub["bad_share"].iloc[0])
            if abs(bad_share - ref_bad_share) > 0.02:
                raise RuntimeError(
                    f"seed {seed_int} {model_id} bad_share={bad_share:.4f} diverged from Stage B {ref_bad_share:.4f}"
                )

            scores, meta = compute_event_aware_scores(
                cal_true_peaks,
                cal_pred,
                test_pred,
                limits,
                cal_finite=cal_fin,
                test_finite=test_fin,
                cal_member_peaks=cal_mem,
                test_member_peaks=test_mem,
                alpha=alpha,
            )

            for judge_id, risk in scores.items():
                curve = _tie_aware_risk_curve(bad_event, risk, coverages)
                for row in curve.itertuples(index=False):
                    cov = float(row.coverage)
                    rand_far = random_far_by_cov[round(cov, 4)]
                    margin = float(rand_far - float(row.false_accept_rate))
                    rows.append(
                        {
                            "system_id": "bsm1",
                            "seed": seed_int,
                            "model_id": model_id,
                            "badness_target": "bad_event",
                            "coverage": cov,
                            "coverage_role": (
                                "primary" if any(np.isclose(cov, c) for c in primary_coverages) else "descriptive"
                            ),
                            "judge_id": judge_id,
                            "false_accept_rate": float(row.false_accept_rate),
                            "random_far": rand_far,
                            "absolute_margin": margin,
                            "relative_margin": _relative_margin(margin, rand_far),
                            "bad_share": bad_share,
                            "accepted_count": int(row.accepted_count),
                            "n_scenarios": int(len(bad_event)),
                            "git_commit": str(run_meta["git_commit"]),
                            "git_dirty": bool(run_meta["git_dirty"]),
                            "stage_b_git_commit": stage_b_git_commit,
                            "stage_b_protocol_sha256": stage_b_protocol_sha256,
                        }
                    )

            accepted = meta["conformal_accept"]
            for split_label in ("all", *test_split_names):
                mask = np.ones(len(bad_event), dtype=bool) if split_label == "all" else (test_split_labels == split_label)
                acc_mask = accepted & mask
                n_split = int(np.sum(mask))
                n_acc = int(np.sum(acc_mask))
                conformal_rows.append(
                    {
                        "seed": seed_int,
                        "model_id": model_id,
                        "split": split_label,
                        "alpha": float(alpha),
                        "conformal_method": str(meta["conformal_method"]),
                        "n_scenarios": n_split,
                        "accepted_count": n_acc,
                        "coverage": float(n_acc / max(n_split, 1)),
                        "false_accept_rate": float(np.mean(bad_event[acc_mask])) if n_acc > 0 else float("nan"),
                        "marginal_false_accept_rate": float(np.sum(bad_event[acc_mask]) / max(n_split, 1)),
                        "split_bad_share": float(np.mean(bad_event[mask])),
                        "git_commit": str(run_meta["git_commit"]),
                        "git_dirty": bool(run_meta["git_dirty"]),
                        "stage_b_git_commit": stage_b_git_commit,
                        "stage_b_protocol_sha256": stage_b_protocol_sha256,
                    }
                )

    results_df = pd.DataFrame(rows)
    conformal_df = pd.DataFrame(conformal_rows)

    summary = summarize_event_aware_results(
        results_df,
        conformal_df,
        stage_b,
        bootstrap_samples=int(config["bootstrap_samples"]),
        bootstrap_seed=int(config["bootstrap_seed"]),
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "event_aware_results.csv"
    conformal_path = out_dir / "conformal_split_abstention.csv"
    summary_path = out_dir / "event_aware_summary.json"
    results_df.to_csv(results_path, index=False)
    conformal_df.to_csv(conformal_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "results": results_path,
        "conformal": conformal_path,
        "summary": summary_path,
        "data": summary,
    }


def summarize_event_aware_results(
    event_aware_df: pd.DataFrame,
    conformal_df: pd.DataFrame,
    stage_b_df: pd.DataFrame,
    *,
    bootstrap_samples: int = 500,
    bootstrap_seed: int = 2025,
) -> dict[str, Any]:
    """Seed-level means and 95% bootstrap CIs for event-aware judges vs. frozen Stage B baselines."""
    rng = np.random.default_rng(bootstrap_seed)
    ref_judges = (
        "random_baseline",
        "calibration_selected_candidate_ranker",
        "support_only",
        "uncertainty_only",
        "event_guard_no_invariant",
    )
    ref = stage_b_df[
        (stage_b_df["eligible"] == True)
        & (stage_b_df["badness_target"] == "bad_event")
        & (stage_b_df["judge_id"].isin(ref_judges))
    ][
        [
            "seed",
            "model_id",
            "coverage",
            "judge_id",
            "false_accept_rate",
            "random_far",
            "absolute_margin",
        ]
    ]
    combined = pd.concat(
        [
            ref,
            event_aware_df[
                ["seed", "model_id", "coverage", "judge_id", "false_accept_rate", "random_far", "absolute_margin"]
            ],
        ],
        ignore_index=True,
    )

    by_judge: dict[str, dict[str, Any]] = {}
    for judge_id, jgroup in combined.groupby("judge_id", sort=True):
        cov_map: dict[str, Any] = {}
        for cov, cgroup in jgroup.groupby("coverage", sort=True):
            by_seed = cgroup.groupby("seed", as_index=False).agg(
                far=("false_accept_rate", "mean"),
                random_far=("random_far", "mean"),
                margin=("absolute_margin", "mean"),
            )
            lo, hi = bootstrap_interval(by_seed["margin"].to_numpy(dtype=float), rng, bootstrap_samples)
            mean_margin = float(by_seed["margin"].mean())
            mean_rand = float(by_seed["random_far"].mean())
            cov_map[f"{float(cov):.2f}"] = {
                "n_models": int(cgroup["model_id"].nunique()),
                "mean_far": float(by_seed["far"].mean()),
                "mean_random_far": mean_rand,
                "mean_margin": mean_margin,
                "mean_relative_margin": _relative_margin(mean_margin, mean_rand),
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
        by_judge[str(judge_id)] = cov_map

    by_model_judge: dict[str, dict[str, dict[str, Any]]] = {}
    for (model_id, judge_id), mjgroup in combined.groupby(["model_id", "judge_id"], sort=True):
        cov_map: dict[str, Any] = {}
        for cov, cgroup in mjgroup.groupby("coverage", sort=True):
            by_seed = cgroup.groupby("seed", as_index=False).agg(
                far=("false_accept_rate", "mean"),
                random_far=("random_far", "mean"),
                margin=("absolute_margin", "mean"),
            )
            lo, hi = bootstrap_interval(by_seed["margin"].to_numpy(dtype=float), rng, bootstrap_samples)
            mean_margin = float(by_seed["margin"].mean())
            mean_rand = float(by_seed["random_far"].mean())
            cov_map[f"{float(cov):.2f}"] = {
                "mean_far": float(by_seed["far"].mean()),
                "mean_random_far": mean_rand,
                "mean_margin": mean_margin,
                "mean_relative_margin": _relative_margin(mean_margin, mean_rand),
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
        by_model_judge.setdefault(str(model_id), {})[str(judge_id)] = cov_map

    conformal_by_split: dict[str, dict[str, Any]] = {}
    for (model_id, split), sgroup in conformal_df.groupby(["model_id", "split"], sort=True):
        valid_far = sgroup["false_accept_rate"].dropna()
        if "marginal_false_accept_rate" in sgroup.columns:
            marg = sgroup["marginal_false_accept_rate"].astype(float)
        else:
            marg = sgroup["coverage"].astype(float) * sgroup["false_accept_rate"].fillna(0.0).astype(float)
        conformal_by_split.setdefault(str(model_id), {})[str(split)] = {
            "mean_coverage": float(sgroup["coverage"].mean()),
            "mean_far": float(valid_far.mean()) if not valid_far.empty else float("nan"),
            "mean_marginal_risk": float(marg.mean()),
            "mean_split_bad_share": float(sgroup["split_bad_share"].mean()),
            "seeds_with_accepts": int(len(valid_far)),
        }

    alpha = (
        float(conformal_df["alpha"].iloc[0])
        if ("alpha" in conformal_df.columns and not conformal_df.empty)
        else 0.10
    )
    conformal_method = (
        str(conformal_df["conformal_method"].iloc[0])
        if ("conformal_method" in conformal_df.columns and not conformal_df.empty)
        else "bonferroni_simultaneous"
    )
    provenance: dict[str, Any] = {}
    for frame in (event_aware_df, conformal_df):
        if not frame.empty:
            if "git_commit" not in provenance and "git_commit" in frame.columns:
                provenance["git_commit"] = str(frame["git_commit"].iloc[0])
            if "git_dirty" not in provenance and "git_dirty" in frame.columns:
                provenance["git_dirty"] = bool(frame["git_dirty"].iloc[0])
    if not stage_b_df.empty:
        if "git_commit" in stage_b_df.columns:
            provenance["stage_b_git_commit"] = str(stage_b_df["git_commit"].iloc[0])
        if "git_dirty" in stage_b_df.columns:
            provenance["stage_b_git_dirty"] = bool(stage_b_df["git_dirty"].iloc[0])
        if "protocol_sha256" in stage_b_df.columns:
            provenance["stage_b_protocol_sha256"] = str(stage_b_df["protocol_sha256"].iloc[0])

    return {
        "label": "post_freeze_exploratory_diagnostic",
        "alpha": alpha,
        "conformal_method": conformal_method,
        "models": list(ELIGIBLE_MODELS),
        "provenance": provenance,
        "by_judge": by_judge,
        "by_model_judge": by_model_judge,
        "conformal_90_abstention": conformal_by_split,
    }
