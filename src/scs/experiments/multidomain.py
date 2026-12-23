"""Post-freeze multi-domain counterfactual refusal benchmark (BSM1, UVa/Padova T1D, PyBaMM SPMe).

Per domain and seed, without reading test labels before scoring:
1. calibration-only eligibility (``judge_calibration_id`` RMSE vs. ``hold_last`` / ``linear_narx``),
2. tie-aware ``bad_event`` / ``bad_rmse`` ranking FAR curves for every refusal judge,
3. 8 selective-risk calibrators evaluated on pooled ``all`` and on each test shift split.

Domains (signed safety limits, ``directions`` = +1 for ``max > L``, -1 for ``min < L``):
- ``bsm1``: 136-state wastewater plant, full-state rollouts from the true initial state,
  5 effluent limits, cached Stage B splits (``configs/v3/stage_b.yaml``).
- ``uva_padova``: 13-state T1D ODE, 1D CGM observed + 60-min history, hypo/hyper CGM limits.
- ``pybamm_battery``: SPMe + lumped thermal Li-ion cell, ``[V, T, eta_sep]`` observed.

Shapes:
- ``peaks``: ``(N, C)`` per-episode safety extrema; ``member_peaks``: ``(M, N, C)``
- ``covariates``: ``(N, D)``; the first ``exog_dim`` columns depend only on actions/disturbances
- ``limits``, ``directions``, ``channel_scales``: ``(C,)``

``random_baseline`` is the exact expectation of a uniformly random ranking (a constant score under
tie-aware ranking), so its FAR equals ``bad_share`` at every coverage with no sampling noise.

Per-split calibrators (``weighted_split_conformal``, ``coverage_adaptive_conformal``,
``weighted_ltt_fsd``) are fit transductively on each split's unlabeled test covariates/predictions,
i.e. they assume the shift regime of a test batch is known; only the ``all`` rows avoid that.

Outputs under ``output_dir``: ``eligibility.csv``, ``ranking_results.csv``,
``selective_risk_results.csv``, ``summary.json``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from scs.experiments.event_aware import (
    bad_event_from_peaks,
    compute_event_aware_scores,
    effluent_limits_vector,
    effluent_peaks,
)
from scs.experiments.registry import load_event_config, make_model_for_config, split_role
from scs.experiments.selective_risk import (
    coverage_adaptive_conformal_accept,
    estimate_density_ratios,
    label_free_event_risk_score,
    ltt_conditional_far,
    max_channel_conformal_accept,
    rcps_marginal_risk,
    weighted_ltt_conditional_far,
    weighted_split_conformal_accept,
)
from scs.experiments.v3 import (
    bootstrap_interval,
    fit_state_scale,
    load_v3_config,
    rmse_threshold_for,
    run_metadata,
    scaled_scenario_rmse,
)
from scs.metrics.selective import relative_margin, sanitize_risk_scores, tie_aware_risk_curve
from scs.models.base import predict_rollouts_compat
from scs.parallel import fit_models_across_seeds_parallel, resolve_workers
from scs.validators.support import SupportDistance

SYSTEMS = ("bsm1", "uva_padova", "pybamm_battery")
BASELINE_MODELS = ("hold_last", "linear_narx")
LEARNED_FAMILIES = ("lstm_world", "ensemble_lstm", "res_mlp_world", "ensemble_res_mlp")
MODEL_FAMILY_MAP = {
    "lstm_world": "recurrent_lstm",
    "ensemble_lstm": "recurrent_lstm",
    "res_mlp_world": "markovian_res_mlp",
    "ensemble_res_mlp": "markovian_res_mlp",
}
SELECTIVE_METHODS = (
    "bonferroni_split_conformal",
    "max_channel_conformal",
    "coverage_adaptive_conformal",
    "weighted_split_conformal",
    "rcps_marginal",
    "ltt_conditional_fsd",
    "ltt_conditional_bonf",
    "weighted_ltt_fsd",
)
_PARTIAL_OBS_COVERAGES = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90)
_PARTIAL_OBS_RUNTIME = {
    "use_history": True,
    "lstm_epochs": 100,
    "lstm_hidden": 64,
    "lstm_layers": 2,
    "res_mlp_hidden": 128,
    "res_mlp_blocks": 2,
    "res_mlp_epochs": 100,
    "ensemble_members": 5,
    "ensemble_seed_offset": 101,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "validation_gap": 0,
    "check_every": 5,
    "patience": 4,
}


def _split_by_role(dataset: dict[str, Any], roles: tuple[str, ...]) -> dict[str, Any]:
    return {k: v for k, v in dataset.items() if split_role(k) in roles}


def _bsm1_spec(config_path: str | Path) -> dict[str, Any]:
    from scs.systems.bsm1 import (
        MEASURED_NAMES,
        bsm1_observable_covariates,
        generate_bsm1_pretest_stage_dataset,
        generate_bsm1_test_stage_dataset,
        hydraulic_projection,
    )

    config = load_v3_config(config_path)
    limits = effluent_limits_vector(load_event_config(config["event_config"]))
    runtime = dict(config.get("model_runtime", {}))
    runtime.setdefault("ensemble_seed_offset", 101)
    runtime.setdefault("res_mlp_hidden", 128)
    runtime.setdefault("res_mlp_blocks", 2)
    runtime.setdefault("res_mlp_epochs", int(runtime.get("lstm_epochs", 120)))
    runtime.setdefault("res_mlp_state_noise_std", 0.05)
    primary = tuple(float(c) for c in config["primary_coverages"])
    cache_root = Path(str(config["data"]["cache_dir"]))
    return {
        "system_id": "bsm1",
        "default_cache_dir": cache_root,
        "default_output_dir": Path("results/v3/stage_b_followup"),
        "channel_names": list(MEASURED_NAMES),
        "limits": limits,
        "directions": np.ones_like(limits),
        "channel_scales": None,  # studentize by the limits themselves (all positive)
        "extrema_fn": effluent_peaks,
        "covariates_fn": lambda b: bsm1_observable_covariates(b.states[:, 0, :], b.actions, b.disturbances),
        "exog_dim": 8,
        "rmse_threshold": rmse_threshold_for(config, "bsm1"),
        "primary_coverages": primary,
        "coverages": primary + tuple(float(c) for c in config.get("descriptive_coverages", [])),
        "runtime": runtime,
        "model_config": config,
        "data_signature": config["data"],
        "projection_fn": hydraulic_projection,
        "pretest_fn": lambda seed, cache_dir, workers: generate_bsm1_pretest_stage_dataset(config, seed, workers=workers),
        "test_fn": lambda seed, cache_dir, workers: generate_bsm1_test_stage_dataset(config, seed, workers=workers),
        "train_path_fn": lambda root, seed: Path(root) / f"seed_{seed}" / "pretest" / "model_train.npz",
        "stage_b_csv": Path("results/v3/stage_b/stage_b_results.csv"),
        "bootstrap_samples": int(config["bootstrap_samples"]),
        "bootstrap_seed": int(config["bootstrap_seed"]),
    }


def _partial_obs_spec(system_id: str, data_kwargs: dict[str, Any]) -> dict[str, Any]:
    if system_id == "uva_padova":
        from scs.systems import uva_padova as mod

        generate, covariates, extrema = (
            lambda seed, cache_dir, workers: mod.generate_uva_padova_dataset(seed=seed, cache_dir=cache_dir, **data_kwargs),
            mod.uva_padova_exogenous_covariates,
            mod.uva_padova_safety_extrema,
        )
        cache_dir, out_dir, exog_dim, rmse_thr = "results/v3/uva_padova_cache", "results/v3/uva_padova", 9, 0.65
        extra = {"lag_steps": 8, "res_mlp_state_noise_std": 0.03}
    else:
        from scs.systems import pybamm_battery as mod

        generate, covariates, extrema = (
            lambda seed, cache_dir, workers: mod.generate_pybamm_battery_dataset(
                seed=seed, cache_dir=cache_dir, workers=workers, **data_kwargs
            ),
            mod.pybamm_exogenous_covariates,
            mod.pybamm_safety_extrema,
        )
        cache_dir, out_dir, exog_dim, rmse_thr = "results/v3/pybamm_cache", "results/v3/pybamm_battery", 6, 0.45
        extra = {"lag_steps": 6, "res_mlp_state_noise_std": 0.02}
    runtime = {**_PARTIAL_OBS_RUNTIME, **extra}
    return {
        "system_id": system_id,
        "default_cache_dir": Path(cache_dir),
        "default_output_dir": Path(out_dir),
        "channel_names": list(mod.SAFETY_CHANNEL_NAMES),
        "limits": mod.SAFETY_LIMITS.copy(),
        "directions": mod.SAFETY_DIRECTIONS.copy(),
        "channel_scales": mod.SAFETY_CHANNEL_SCALES.copy(),
        "extrema_fn": extrema,
        "covariates_fn": lambda b: covariates(b.actions, b.disturbances),
        "exog_dim": exog_dim,
        "rmse_threshold": rmse_thr,
        "primary_coverages": (0.05, 0.10),
        "coverages": _PARTIAL_OBS_COVERAGES,
        "runtime": runtime,
        "model_config": {"systems": [system_id], "model_runtime": runtime},
        "data_signature": dict(data_kwargs),
        "projection_fn": None,
        # Episode generation is cached on disk, so pretest/test calls share one simulation.
        "pretest_fn": lambda seed, cache_dir, workers: _split_by_role(
            generate(seed, cache_dir, workers), ("model_train", "judge_calibration")
        ),
        "test_fn": lambda seed, cache_dir, workers: _split_by_role(generate(seed, cache_dir, workers), ("judge_test",)),
        "train_path_fn": lambda root, seed: Path(root) / f"seed_{seed}" / "model_train.npz",
        "stage_b_csv": None,
        "bootstrap_samples": 500,
        "bootstrap_seed": 2025,
    }


def get_domain_spec(
    system_id: str,
    *,
    config_path: str | Path = "configs/v3/stage_b.yaml",
    data_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Domain simulator, signed safety-limit contract, covariates, and model runtime settings."""
    if system_id == "bsm1":
        if data_kwargs:
            raise ValueError("bsm1 data settings come from the Stage B config, not data_kwargs")
        return _bsm1_spec(config_path)
    if system_id in ("uva_padova", "pybamm_battery"):
        return _partial_obs_spec(system_id, dict(data_kwargs or {}))
    raise ValueError(f"unsupported system_id: {system_id!r} (expected one of {SYSTEMS})")


def _rollout_summary(
    model: Any,
    batch: Any,
    state_scale: tuple[np.ndarray, np.ndarray],
    extrema_fn: Callable[[np.ndarray], np.ndarray],
    projection_fn: Callable | None,
) -> dict[str, Any]:
    """Roll out once: mean peaks ``(N, C)``, member peaks ``(M, N, C)``, finite mask, RMSE, state spread."""
    initial = batch.states[:, 0, :]
    project = projection_fn(batch.disturbances) if projection_fn is not None else None
    members = getattr(model, "members", None)

    def _predict(m: Any) -> np.ndarray:
        return predict_rollouts_compat(
            m, initial, batch.actions, batch.disturbances, history=batch.measured_history, project=project
        )

    if members:
        member_preds = np.stack([_predict(m) for m in members], axis=0)  # (M, N, T + 1, D)
        mean_pred = np.mean(member_preds, axis=0)
        finite = np.isfinite(mean_pred).all(axis=(1, 2)) & np.isfinite(member_preds).all(axis=(0, 2, 3))
        active, std = state_scale
        unc_full = np.mean(np.std(member_preds[..., active] / std, axis=0), axis=(1, 2))
        member_peaks = extrema_fn(member_preds)
    else:
        mean_pred = _predict(model)
        finite = np.isfinite(mean_pred).all(axis=(1, 2))
        unc_full = np.full(batch.n_trajectories, np.nan, dtype=float)
        member_peaks = None
    return {
        "pred_peaks": extrema_fn(mean_pred),
        "member_peaks": member_peaks,
        "finite": finite,
        "rmse": scaled_scenario_rmse(mean_pred, batch.states, state_scale=state_scale),
        "unc_full": unc_full,
    }


def rollout_cache_key(system_id: str, model_id: str, seed: int, runtime: dict[str, Any], data_signature: Any) -> str:
    payload = {
        "system_id": system_id,
        "model_id": model_id,
        "seed": int(seed),
        "runtime": runtime,
        "data_kwargs": data_signature,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def save_rollout_cache(path: Path, cache_key: str, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"cache_key": np.asarray(cache_key), **{k: np.asarray(v) for k, v in payload.items() if v is not None}}
    np.savez_compressed(path, **arrays)


def load_rollout_cache(path: Path, expected_key: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        if "cache_key" not in data.files or str(data["cache_key"].tolist()) != expected_key:
            return None
        return {k: data[k] for k in data.files if k != "cache_key"}
    except (OSError, ValueError):
        return None


def evaluate_selective_risk_methods(
    *,
    cal_true_peaks: np.ndarray,
    cal_pred_peaks: np.ndarray,
    cal_finite: np.ndarray,
    cal_member_peaks: np.ndarray | None,
    cal_covariates: np.ndarray,
    test_true_peaks: np.ndarray,
    test_pred_peaks: np.ndarray,
    test_finite: np.ndarray,
    test_member_peaks: np.ndarray | None,
    test_covariates: np.ndarray,
    test_split_labels: np.ndarray,
    limits: np.ndarray,
    exog_dim: int,
    alpha: float = 0.10,
    delta: float = 0.10,
    seed: int = 0,
    directions: np.ndarray | None = None,
    channel_scales: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all ``SELECTIVE_METHODS`` on pooled ``all`` and on each test split label."""
    cal_bad = bad_event_from_peaks(cal_true_peaks, cal_pred_peaks, limits, finite_mask=cal_finite, directions=directions)
    test_bad = bad_event_from_peaks(
        test_true_peaks, test_pred_peaks, limits, finite_mask=test_finite, directions=directions
    )

    # Label-free risk score for RCPS/LTT, so calibration (score, bad) pairs carry no selection bias.
    cal_scores, test_scores, cal_scale, test_scale = label_free_event_risk_score(
        cal_pred_peaks,
        test_pred_peaks,
        limits,
        cal_finite=cal_finite,
        test_finite=test_finite,
        cal_member_peaks=cal_member_peaks,
        test_member_peaks=test_member_peaks,
        channel_scales=channel_scales,
    )
    _, base_meta = compute_event_aware_scores(
        cal_true_peaks,
        cal_pred_peaks,
        test_pred_peaks,
        limits,
        cal_finite=cal_finite,
        test_finite=test_finite,
        cal_member_peaks=cal_member_peaks,
        test_member_peaks=test_member_peaks,
        alpha=alpha,
        directions=directions,
        channel_scales=channel_scales,
    )
    conformal_kw = dict(cal_finite=cal_finite, cal_scale=cal_scale, alpha=alpha)
    max_conf_all, _ = max_channel_conformal_accept(
        cal_true_peaks, cal_pred_peaks, test_pred_peaks, limits, test_finite=test_finite, test_scale=test_scale, **conformal_kw
    )
    rcps_lam, _ = rcps_marginal_risk(cal_scores, cal_bad, alpha=alpha, delta=delta)
    ltt_fsd_lam, _ = ltt_conditional_far(cal_scores, cal_bad, alpha=alpha, delta=delta, procedure="fsd")
    ltt_bonf_lam, _ = ltt_conditional_far(cal_scores, cal_bad, alpha=alpha, delta=delta, procedure="bonferroni")
    global_accepts = {
        "bonferroni_split_conformal": np.asarray(base_meta["conformal_accept"], dtype=bool),
        "max_channel_conformal": max_conf_all,
        "rcps_marginal": test_finite & (test_scores <= rcps_lam),
        "ltt_conditional_fsd": test_finite & (test_scores <= ltt_fsd_lam),
        "ltt_conditional_bonf": test_finite & (test_scores <= ltt_bonf_lam),
    }

    d_exog = min(int(exog_dim), int(cal_covariates.shape[1]))
    cal_exog = cal_covariates[:, :d_exog]
    split_names = sorted({str(s) for s in test_split_labels.tolist()})
    rows: list[dict[str, Any]] = []
    for split_label in ("all", *split_names):
        mask = np.ones(len(test_bad), dtype=bool) if split_label == "all" else (test_split_labels == split_label)
        sub_bad, sub_pred, sub_fin = test_bad[mask], test_pred_peaks[mask], test_finite[mask]
        sub_scale, sub_scores = test_scale[mask], test_scores[mask]
        n_split = int(len(sub_bad))

        # Cross-fitted density ratio strictly from unlabeled exogenous covariates of this split.
        cal_w, test_w, dom_diag = estimate_density_ratios(
            cal_exog, test_covariates[mask, :d_exog], reg_c=1.0, clip_eps=1e-3, n_folds=5, random_state=int(seed)
        )
        cov_adapt_acc, _ = coverage_adaptive_conformal_accept(
            cal_true_peaks, cal_pred_peaks, sub_pred, limits, test_finite=sub_fin, test_scale=sub_scale, **conformal_kw
        )
        w_conf_acc, w_conf_meta = weighted_split_conformal_accept(
            cal_true_peaks,
            cal_pred_peaks,
            sub_pred,
            limits,
            test_finite=sub_fin,
            test_scale=sub_scale,
            cal_weights=cal_w,
            test_weights=test_w,
            **conformal_kw,
        )
        w_ltt_lam, _ = weighted_ltt_conditional_far(cal_scores, cal_bad, cal_w, alpha=alpha, delta=delta, procedure="fsd")

        method_accepts = {
            **{k: v[mask] for k, v in global_accepts.items()},
            "coverage_adaptive_conformal": cov_adapt_acc,
            "weighted_split_conformal": w_conf_acc,
            "weighted_ltt_fsd": sub_fin & (sub_scores <= w_ltt_lam),
        }
        for method_id in SELECTIVE_METHODS:
            acc = method_accepts[method_id]
            n_acc = int(np.sum(acc))
            n_fa = int(np.sum(sub_bad & acc))
            rows.append(
                {
                    "split": split_label,
                    "method_id": method_id,
                    "alpha": float(alpha),
                    "delta": float(delta),
                    "n_scenarios": n_split,
                    "accepted_count": n_acc,
                    "false_accept_count": n_fa,
                    "coverage": float(n_acc / max(n_split, 1)),
                    "conditional_far": float(n_fa / n_acc) if n_acc > 0 else float("nan"),
                    "marginal_risk": float(n_fa / max(n_split, 1)),
                    "split_bad_share": float(np.mean(sub_bad)),
                    "domain_auc": float(dom_diag["domain_auc"]),
                    "kish_ess": float(dom_diag["kish_ess"]),
                    "ess_fraction": float(dom_diag["ess_fraction"]),
                    "ood_refused_fraction": float(w_conf_meta["ood_refused_fraction"]),
                }
            )
    return rows


def summarize_benchmark(
    eligibility_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
    selective_df: pd.DataFrame,
    *,
    bootstrap_samples: int = 500,
    bootstrap_seed: int = 2025,
) -> dict[str, Any]:
    """Aggregate eligibility, ranking FAR (seed means + bootstrap CIs), and selective-risk tables.

    Selective risk reports both the mean of per-seed conditional FAR over seeds that accepted
    anything (``mean_conditional_far``) and the pooled ratio ``sum(false accepts) / sum(accepts)``
    over all seeds (``pooled_conditional_far``), plus how many seeds abstained entirely.
    """
    rng = np.random.default_rng(bootstrap_seed)
    eligibility_map = {
        str(row.model_id): {
            "family": str(row.family),
            "id_rmse_mean": float(row.id_rmse_mean),
            "id_rmse_std": float(row.id_rmse_std),
            "ctrl_rmse_mean": None if pd.isna(row.ctrl_rmse_mean) else float(row.ctrl_rmse_mean),
            "eligible": bool(row.eligible),
        }
        for row in eligibility_df.itertuples(index=False)
    }

    ranking: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for (target, model_id, judge_id), grp in ranking_df.groupby(["badness_target", "model_id", "judge_id"], sort=True):
        cov_map: dict[str, Any] = {}
        for cov, cgrp in grp.groupby("coverage", sort=True):
            lo, hi = bootstrap_interval(cgrp["absolute_margin"].to_numpy(dtype=float), rng, bootstrap_samples)
            m_margin = float(cgrp["absolute_margin"].mean())
            m_rand = float(cgrp["random_far"].mean())
            cov_map[f"{float(cov):.2f}"] = {
                "mean_far": float(cgrp["false_accept_rate"].mean()),
                "mean_random_far": m_rand,
                "mean_margin": m_margin,
                "mean_relative_margin": relative_margin(m_margin, m_rand),
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
        ranking.setdefault(str(target), {}).setdefault(str(model_id), {})[str(judge_id)] = cov_map

    alpha_val = float(selective_df["alpha"].iloc[0]) if not selective_df.empty else 0.10
    delta_val = float(selective_df["delta"].iloc[0]) if not selective_df.empty else 0.10
    selective: dict[str, dict[str, dict[str, Any]]] = {}
    for (model_id, split, method_id), grp in selective_df.groupby(["model_id", "split", "method_id"], sort=True):
        valid_far = grp["conditional_far"].dropna()
        n_acc_total = int(grp["accepted_count"].sum())
        n_fa_total = int(grp["false_accept_count"].sum())
        selective.setdefault(str(model_id), {}).setdefault(str(split), {})[str(method_id)] = {
            "mean_coverage": float(grp["coverage"].mean()),
            "mean_conditional_far": float(valid_far.mean()) if len(valid_far) else None,
            "pooled_conditional_far": float(n_fa_total / n_acc_total) if n_acc_total else None,
            "total_accepted": n_acc_total,
            "mean_marginal_risk": float(grp["marginal_risk"].mean()),
            "mean_split_bad_share": float(grp["split_bad_share"].mean()),
            "n_seeds": int(len(grp)),
            "seeds_with_accepts": int(len(valid_far)),
            "abstained_seeds": int(len(grp) - len(valid_far)),
            "cond_far_violation_seeds": int((valid_far > alpha_val + 1e-12).sum()),
            "marg_risk_violation_seeds": int((grp["marginal_risk"].astype(float) > alpha_val + 1e-12).sum()),
            "mean_domain_auc": float(grp["domain_auc"].mean()),
            "mean_kish_ess": float(grp["kish_ess"].mean()),
            "mean_ess_fraction": float(grp["ess_fraction"].mean()),
            "mean_ood_refused_fraction": float(grp["ood_refused_fraction"].mean()),
        }

    provenance: dict[str, Any] = {}
    if not selective_df.empty:
        for col in ("git_commit", "git_dirty", "stage_b_git_commit", "stage_b_protocol_sha256"):
            if col in selective_df.columns:
                val = selective_df[col].iloc[0]
                provenance[col] = bool(val) if col == "git_dirty" else str(val)
    return {
        "alpha": alpha_val,
        "delta": delta_val,
        "models": list(LEARNED_FAMILIES),
        "eligibility": eligibility_map,
        "ranking": ranking,
        "selective_risk": selective,
        "provenance": provenance,
    }


def _stage_b_provenance(stage_b: pd.DataFrame, run_meta: dict[str, Any]) -> dict[str, str]:
    if stage_b.empty:
        return {}
    return {
        "stage_b_git_commit": str(stage_b["git_commit"].iloc[0]) if "git_commit" in stage_b.columns else "",
        "stage_b_protocol_sha256": (
            str(stage_b["protocol_sha256"].iloc[0])
            if "protocol_sha256" in stage_b.columns
            else str(run_meta.get("protocol_sha256", ""))
        ),
    }


def run_multidomain_benchmark(
    system_id: str,
    *,
    seeds: list[int] | None = None,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    config_path: str | Path = "configs/v3/stage_b.yaml",
    workers: int = 0,
    alpha: float = 0.10,
    delta: float = 0.10,
    use_cache: bool = True,
    runtime_overrides: dict[str, Any] | None = None,
    data_kwargs: dict[str, Any] | None = None,
    bootstrap_samples: int | None = None,
    bootstrap_seed: int | None = None,
) -> dict[str, Any]:
    """Run calibration eligibility, ranking FAR, and selective-risk control on ``system_id``."""
    spec = get_domain_spec(system_id, config_path=config_path, data_kwargs=data_kwargs)
    runtime = dict(spec["runtime"])
    if runtime_overrides:
        runtime.update(runtime_overrides)
    model_config = {**spec["model_config"], "model_runtime": runtime}
    data_signature = spec["data_signature"]

    seed_list = [int(s) for s in (seeds if seeds is not None else list(range(10)))]
    effective_workers = resolve_workers(workers)
    cache_root = Path(cache_dir) if cache_dir is not None else Path(spec["default_cache_dir"])
    data_cache = cache_root if use_cache else None
    out_dir = Path(output_dir) if output_dir is not None else Path(spec["default_output_dir"])
    rollout_cache_dir = cache_root / "rollouts"

    limits, directions, channel_scales = spec["limits"], spec["directions"], spec["channel_scales"]
    extrema_fn, covariates_fn, projection_fn = spec["extrema_fn"], spec["covariates_fn"], spec["projection_fn"]
    coverages = [float(c) for c in spec["coverages"]]
    primary_coverages = spec["primary_coverages"]
    rmse_threshold = float(spec["rmse_threshold"])
    run_meta = run_metadata()
    stage_b_csv = spec["stage_b_csv"]
    stage_b = pd.read_csv(stage_b_csv) if stage_b_csv is not None and Path(stage_b_csv).is_file() else pd.DataFrame()
    provenance_cols = {
        "git_commit": str(run_meta["git_commit"]),
        "git_dirty": bool(run_meta["git_dirty"]),
        **_stage_b_provenance(stage_b, run_meta),
    }

    pretests: dict[int, dict[str, Any]] = {}
    state_scales: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    train_paths: dict[int, str] = {}
    state_dims: dict[int, int] = {}
    models_to_fit: dict[int, dict[str, Any]] = {}
    rollouts: dict[tuple[int, str], dict[str, Any]] = {}
    baseline_id_rmses: dict[tuple[int, str], float] = {}

    # Phase 1: train/calibration splits, baseline eligibility RMSE on cal_id, rollout-cache lookup.
    for seed_int in seed_list:
        pretest = spec["pretest_fn"](seed_int, data_cache, effective_workers)
        pretests[seed_int] = pretest
        train_batch = pretest["model_train"]
        state_dims[seed_int] = int(train_batch.states.shape[-1])
        state_scale = fit_state_scale(train_batch.states)
        state_scales[seed_int] = state_scale
        train_paths[seed_int] = str(spec["train_path_fn"](cache_root, seed_int))

        cal_id = pretest["judge_calibration_id"]
        project = projection_fn(cal_id.disturbances) if projection_fn is not None else None
        for base_id in BASELINE_MODELS:
            bm = make_model_for_config(base_id, seed_int, model_config, system_id=system_id)
            bm.fit(train_batch)
            pred_id = predict_rollouts_compat(
                bm, cal_id.states[:, 0, :], cal_id.actions, cal_id.disturbances,
                history=cal_id.measured_history, project=project,
            )
            baseline_id_rmses[(seed_int, base_id)] = float(
                scaled_scenario_rmse(pred_id, cal_id.states, state_scale=state_scale).mean()
            )

        for model_id in LEARNED_FAMILIES:
            key = rollout_cache_key(system_id, model_id, seed_int, runtime, data_signature)
            loaded = load_rollout_cache(rollout_cache_dir / f"seed_{seed_int}_{model_id}.npz", key) if use_cache else None
            if loaded is not None:
                rollouts[(seed_int, model_id)] = loaded
            else:
                models_to_fit.setdefault(seed_int, {})[model_id] = make_model_for_config(
                    model_id, seed_int, model_config, system_id=system_id
                )

    # Phase 2: fit uncached learned models, in parallel across cores when the train split is on disk.
    if models_to_fit:
        on_disk = all(Path(train_paths[s]).is_file() for s in models_to_fit)
        if effective_workers <= 1 or not on_disk:
            for seed_int, models in models_to_fit.items():
                for model in models.values():
                    model.fit(pretests[seed_int]["model_train"])
        else:
            fit_models_across_seeds_parallel(
                f"post-freeze-{system_id}", system_id, models_to_fit, train_paths, state_dims, workers=effective_workers
            )

    # Phase 3: roll out newly fitted models once and cache compact per-episode summaries.
    for seed_int, models in models_to_fit.items():
        pretest = pretests[seed_int]
        cal_batches = _split_by_role(pretest, ("judge_calibration",))
        test_batches = spec["test_fn"](seed_int, data_cache, effective_workers)
        cal_names, test_names = sorted(cal_batches), sorted(test_batches)
        support = SupportDistance()
        support.fit(pretest["model_train"])

        def _cat(batches: dict[str, Any], names: list[str], fn: Callable[[Any], np.ndarray]) -> np.ndarray:
            return np.concatenate([fn(batches[s]) for s in names], axis=0)

        def _labels(batches: dict[str, Any], names: list[str]) -> np.ndarray:
            return np.concatenate([np.array([s] * batches[s].n_trajectories) for s in names], axis=0)

        shared = {
            "cal_true_peaks": _cat(cal_batches, cal_names, lambda b: extrema_fn(b.states)),
            "cal_split_labels": _labels(cal_batches, cal_names),
            "cal_covariates": _cat(cal_batches, cal_names, covariates_fn),
            "test_true_peaks": _cat(test_batches, test_names, lambda b: extrema_fn(b.states)),
            "test_split_labels": _labels(test_batches, test_names),
            "test_covariates": _cat(test_batches, test_names, covariates_fn),
            "test_support": _cat(test_batches, test_names, support.score_batch),
        }
        for model_id, model in models.items():
            payload = dict(shared)
            for prefix, batches, names in (("cal", cal_batches, cal_names), ("test", test_batches, test_names)):
                parts = [_rollout_summary(model, batches[s], state_scales[seed_int], extrema_fn, projection_fn) for s in names]
                for field in ("pred_peaks", "finite", "rmse", "unc_full"):
                    payload[f"{prefix}_{field}"] = np.concatenate([p[field] for p in parts], axis=0)
                payload[f"{prefix}_member_peaks"] = (
                    np.concatenate([p["member_peaks"] for p in parts], axis=1) if parts[0]["member_peaks"] is not None else None
                )
            if use_cache:
                key = rollout_cache_key(system_id, model_id, seed_int, runtime, data_signature)
                save_rollout_cache(rollout_cache_dir / f"seed_{seed_int}_{model_id}.npz", key, payload)
            rollouts[(seed_int, model_id)] = {k: v for k, v in payload.items() if v is not None}
            print(f"post-freeze {system_id} rolled out seed {seed_int} {model_id}", flush=True)

    # Phase 4: calibration-only eligibility (decided before any test metric is scored).
    hold_last_mean = float(np.mean([baseline_id_rmses[(s, "hold_last")] for s in seed_list]))
    linear_narx_mean = float(np.mean([baseline_id_rmses[(s, "linear_narx")] for s in seed_list]))
    baseline_cols = {"baseline_hold_last_id_rmse": hold_last_mean, "baseline_linear_narx_id_rmse": linear_narx_mean}
    elig_rows: list[dict[str, Any]] = []
    for base_id in BASELINE_MODELS:
        vals = [baseline_id_rmses[(s, base_id)] for s in seed_list]
        elig_rows.append(
            {
                "system_id": system_id, "model_id": base_id, "family": "baseline", "n_seeds": len(seed_list),
                "id_rmse_mean": float(np.mean(vals)), "id_rmse_std": float(np.std(vals)),
                "ctrl_rmse_mean": float("nan"), **baseline_cols, "eligible": False,
            }
        )
    eligible_set: set[str] = set()
    for model_id in LEARNED_FAMILIES:
        id_vals, ctrl_vals = [], []
        for seed_int in seed_list:
            rec = rollouts[(seed_int, model_id)]
            cal_lbl, cal_rmse = rec["cal_split_labels"].astype(str), rec["cal_rmse"].astype(float)
            id_vals.append(float(np.mean(cal_rmse[cal_lbl == "judge_calibration_id"])))
            ctrl_vals.append(float(np.mean(cal_rmse[cal_lbl == "judge_calibration_control"])))
        id_mean = float(np.mean(id_vals))
        is_elig = bool(np.isfinite(id_mean) and id_mean < hold_last_mean and id_mean < linear_narx_mean)
        if is_elig:
            eligible_set.add(model_id)
        elig_rows.append(
            {
                "system_id": system_id, "model_id": model_id, "family": MODEL_FAMILY_MAP[model_id],
                "n_seeds": len(seed_list), "id_rmse_mean": id_mean, "id_rmse_std": float(np.std(id_vals)),
                "ctrl_rmse_mean": float(np.mean(ctrl_vals)), **baseline_cols, "eligible": is_elig,
            }
        )
    eligibility_df = pd.DataFrame(elig_rows)

    # Phase 5: ranking curves and selective-risk calibrators across seeds, models, and splits.
    ranking_rows: list[dict[str, Any]] = []
    selective_rows: list[dict[str, Any]] = []
    for seed_int in seed_list:
        for model_id in LEARNED_FAMILIES:
            rec = rollouts[(seed_int, model_id)]
            cal_true, cal_pred = rec["cal_true_peaks"].astype(float), rec["cal_pred_peaks"].astype(float)
            cal_fin = rec["cal_finite"].astype(bool)
            cal_mem = rec["cal_member_peaks"].astype(float) if "cal_member_peaks" in rec else None
            test_true, test_pred = rec["test_true_peaks"].astype(float), rec["test_pred_peaks"].astype(float)
            test_fin = rec["test_finite"].astype(bool)
            test_mem = rec["test_member_peaks"].astype(float) if "test_member_peaks" in rec else None
            test_rmse, test_unc = rec["test_rmse"].astype(float), rec["test_unc_full"].astype(float)
            ids = {"system_id": system_id, "seed": seed_int, "model_id": model_id,
                   "family": MODEL_FAMILY_MAP[model_id], "eligible": model_id in eligible_set}

            bad_event = bad_event_from_peaks(test_true, test_pred, limits, finite_mask=test_fin, directions=directions)
            bad_rmse = (~test_fin) | (~np.isfinite(test_rmse)) | (test_rmse > rmse_threshold)
            if not stage_b.empty and model_id in {"lstm_world", "ensemble_lstm"}:
                ref = stage_b[
                    (stage_b["seed"] == seed_int) & (stage_b["model_id"] == model_id)
                    & (stage_b["badness_target"] == "bad_event") & (stage_b["judge_id"] == "random_baseline")
                ]
                if not ref.empty and abs(float(np.mean(bad_event)) - float(ref["bad_share"].iloc[0])) > 0.02:
                    raise RuntimeError(
                        f"seed {seed_int} {model_id} bad_share={np.mean(bad_event):.4f} diverged from Stage B "
                        f"{float(ref['bad_share'].iloc[0]):.4f}"
                    )

            ea_scores, _ = compute_event_aware_scores(
                cal_true, cal_pred, test_pred, limits, cal_finite=cal_fin, test_finite=test_fin,
                cal_member_peaks=cal_mem, test_member_peaks=test_mem, alpha=alpha,
                directions=directions, channel_scales=channel_scales,
            )
            _, lf_test_scores, _, _ = label_free_event_risk_score(
                cal_pred, test_pred, limits, cal_finite=cal_fin, test_finite=test_fin,
                cal_member_peaks=cal_mem, test_member_peaks=test_mem, channel_scales=channel_scales,
            )
            judges: dict[str, np.ndarray] = {
                "random_baseline": np.zeros(len(bad_event)),  # constant score = exact random-ranking expectation
                "support_only": sanitize_risk_scores(rec["test_support"].astype(float)),
                "studentized_event_margin": sanitize_risk_scores(lf_test_scores),
                **ea_scores,
            }
            if np.isfinite(test_unc).any():
                judges["uncertainty_only"] = sanitize_risk_scores(test_unc)

            for target_name, labels in (("bad_event", bad_event), ("bad_rmse", bad_rmse)):
                bad_share = float(np.mean(labels))
                for judge_id, risk in judges.items():
                    for r in tie_aware_risk_curve(labels, risk, coverages).itertuples(index=False):
                        cov, far = float(r.coverage), float(r.false_accept_rate)
                        ranking_rows.append(
                            {
                                **ids,
                                "badness_target": target_name,
                                "coverage": cov,
                                "coverage_role": "primary" if any(np.isclose(cov, c) for c in primary_coverages) else "descriptive",
                                "judge_id": judge_id,
                                "false_accept_rate": far,
                                "random_far": bad_share,
                                "absolute_margin": bad_share - far,
                                "relative_margin": relative_margin(bad_share - far, bad_share),
                                "bad_share": bad_share,
                                "accepted_count": int(r.accepted_count),
                                "n_scenarios": int(len(labels)),
                                **provenance_cols,
                            }
                        )

            sel_rows = evaluate_selective_risk_methods(
                cal_true_peaks=cal_true, cal_pred_peaks=cal_pred, cal_finite=cal_fin, cal_member_peaks=cal_mem,
                cal_covariates=rec["cal_covariates"].astype(float),
                test_true_peaks=test_true, test_pred_peaks=test_pred, test_finite=test_fin, test_member_peaks=test_mem,
                test_covariates=rec["test_covariates"].astype(float),
                test_split_labels=rec["test_split_labels"].astype(str),
                limits=limits, exog_dim=int(spec["exog_dim"]), alpha=alpha, delta=delta, seed=seed_int,
                directions=directions, channel_scales=channel_scales,
            )
            selective_rows.extend({**ids, **row, **provenance_cols} for row in sel_rows)

    ranking_df = pd.DataFrame(ranking_rows)
    selective_df = pd.DataFrame(selective_rows)
    summary = summarize_benchmark(
        eligibility_df,
        ranking_df,
        selective_df,
        bootstrap_samples=int(bootstrap_samples if bootstrap_samples is not None else spec["bootstrap_samples"]),
        bootstrap_seed=int(bootstrap_seed if bootstrap_seed is not None else spec["bootstrap_seed"]),
    )
    summary.update(
        {
            "label": f"post_freeze_{system_id}",
            "system_id": system_id,
            "safety_channels": spec["channel_names"],
            "safety_limits": np.asarray(limits, dtype=float).tolist(),
            "safety_directions": np.asarray(directions, dtype=float).tolist(),
            "rmse_threshold": rmse_threshold,
        }
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "eligibility": out_dir / "eligibility.csv",
        "ranking": out_dir / "ranking_results.csv",
        "selective_risk": out_dir / "selective_risk_results.csv",
        "summary": out_dir / "summary.json",
    }
    eligibility_df.to_csv(paths["eligibility"], index=False)
    ranking_df.to_csv(paths["ranking"], index=False)
    selective_df.to_csv(paths["selective_risk"], index=False)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**paths, "data": summary}
