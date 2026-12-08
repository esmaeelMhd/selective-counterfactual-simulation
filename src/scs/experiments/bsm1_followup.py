"""Post-freeze BSM1 follow-up: multi-family eligibility & shift-aware selective risk control.

Evaluates two distinct learned architecture families across the exact 10 cached Stage B BSM1
seeds (``0-9``) without modifying the frozen confirmatory protocol or Stage B outputs:
- Recurrent family: ``lstm_world``, ``ensemble_lstm`` (5 members)
- Non-recurrent Markovian family: ``res_mlp_world``, ``ensemble_res_mlp`` (5 members)

Outputs compact machine-readable tables:
- ``eligibility.csv``: calibration-only ``judge_calibration_id`` standardized RMSE vs.
  ``hold_last`` and ``linear_narx`` baselines
- ``ranking_results.csv``: tie-aware FAR curves on ``bad_event`` and ``bad_rmse``
- ``selective_risk_results.csv``: per-split marginal risk, conditional FAR, coverage, and
  covariate-shift diagnostics across split conformal, weighted conformal, RCPS, LTT, and
  shift-aware weighted/OOD-gated LTT at target ``alpha`` and confidence ``1 - delta``
- ``followup_summary.json``: aggregated seed means, 95% bootstrap CIs, and provenance
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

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
    bsm1_observable_covariates,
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
    _fit_models_across_seeds_parallel,
    _relative_margin,
    _sanitize_risk_scores,
    _support_scores,
    _tie_aware_risk_curve,
    bootstrap_interval,
    fit_state_scale,
    load_v3_config,
    rmse_threshold_for,
    run_metadata,
    scaled_scenario_rmse,
)
from scs.models.base import predict_rollouts_compat
from scs.parallel import resolve_workers
from scs.systems.bsm1 import (
    generate_bsm1_pretest_stage_dataset,
    generate_bsm1_test_stage_dataset,
    hydraulic_projection,
)
from scs.validators.support import SupportDistance

BASELINE_MODELS = ("hold_last", "linear_narx")
LEARNED_FAMILIES = ("lstm_world", "ensemble_lstm", "res_mlp_world", "ensemble_res_mlp")
MODEL_FAMILY_MAP = {
    "lstm_world": "recurrent_lstm",
    "ensemble_lstm": "recurrent_lstm",
    "res_mlp_world": "markovian_res_mlp",
    "ensemble_res_mlp": "markovian_res_mlp",
}


def _rollout_summary(
    model: Any,
    batch: Any,
    state_scale: tuple[np.ndarray, np.ndarray],
) -> dict[str, Any]:
    """Roll out a model once and extract peaks, optional member peaks, standardized RMSE, and 136-state spread."""
    initial = batch.states[:, 0, :]
    project = hydraulic_projection(batch.disturbances)
    members = getattr(model, "members", None)
    active, std = state_scale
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
        rmse = scaled_scenario_rmse(mean_pred, batch.states, state_scale=state_scale)
        scaled_members = member_preds[..., active] / std
        unc_136 = np.mean(np.std(scaled_members, axis=0), axis=(1, 2))
        return {
            "pred_peaks": effluent_peaks(mean_pred),
            "member_peaks": effluent_peaks(member_preds),
            "finite": finite,
            "rmse": rmse,
            "unc_136": unc_136,
        }
    pred = predict_rollouts_compat(
        model,
        initial,
        batch.actions,
        batch.disturbances,
        history=batch.measured_history,
        project=project,
    )
    finite = np.isfinite(pred).all(axis=(1, 2))
    rmse = scaled_scenario_rmse(pred, batch.states, state_scale=state_scale)
    unc_136 = np.full(batch.n_trajectories, np.nan, dtype=float)
    return {
        "pred_peaks": effluent_peaks(pred),
        "member_peaks": None,
        "finite": finite,
        "rmse": rmse,
        "unc_136": unc_136,
    }


def _rollout_cache_key(model_id: str, seed: int, runtime: dict[str, Any]) -> str:
    relevant = {
        "model_id": model_id,
        "seed": int(seed),
        "ensemble_members": int(runtime.get("ensemble_members", 5)),
        "lstm_epochs": int(runtime.get("lstm_epochs", 120)),
        "lstm_hidden": int(runtime.get("lstm_hidden", 64)),
        "lstm_layers": int(runtime.get("lstm_layers", 2)),
        "res_mlp_hidden": int(runtime.get("res_mlp_hidden", 128)),
        "res_mlp_blocks": int(runtime.get("res_mlp_blocks", 2)),
        "res_mlp_epochs": int(runtime.get("res_mlp_epochs", runtime.get("lstm_epochs", 120))),
        "res_mlp_state_noise_std": float(runtime.get("res_mlp_state_noise_std", 0.05)),
        "early_stopping": bool(runtime.get("early_stopping", True)),
        "validation_fraction": float(runtime.get("validation_fraction", 0.15)),
        "validation_gap": int(runtime.get("validation_gap", 18)),
        "check_every": int(runtime.get("check_every", 5)),
        "patience": int(runtime.get("patience", 3)),
    }
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _save_rollout_cache(path: Path, cache_key: str, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {"cache_key": np.asarray(cache_key)}
    for k, v in payload.items():
        if v is None:
            continue
        arrays[k] = np.asarray(v)
    np.savez_compressed(path, **arrays)


def _load_rollout_cache(path: Path, expected_key: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        if "cache_key" not in data.files or str(data["cache_key"].tolist()) != expected_key:
            return None
        out: dict[str, Any] = {}
        for k in data.files:
            if k == "cache_key":
                continue
            out[k] = data[k]
        return out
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
    alpha: float = 0.10,
    delta: float = 0.10,
    seed: int = 0,
    directions: np.ndarray | None = None,
    channel_scales: np.ndarray | None = None,
    exog_dim: int | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all 8 selective-risk abstention methods across pooled ``all`` and each shift split."""
    cal_bad = bad_event_from_peaks(
        cal_true_peaks, cal_pred_peaks, limits, finite_mask=cal_finite, directions=directions
    )
    test_bad = bad_event_from_peaks(
        test_true_peaks, test_pred_peaks, limits, finite_mask=test_finite, directions=directions
    )

    # Label-free risk score for RCPS and LTT (zero calibration label dependence -> exact finite-sample validity).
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

    # Unweighted simultaneous Bonferroni split conformal (baseline from event_aware.py).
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
    bonf_accept_all = np.asarray(base_meta["conformal_accept"], dtype=bool)

    # Unweighted supremum simultaneous split conformal (exact marginal risk <= alpha without Bonferroni factor).
    max_conf_accept_all, _ = max_channel_conformal_accept(
        cal_true_peaks,
        cal_pred_peaks,
        test_pred_peaks,
        limits,
        cal_finite=cal_finite,
        test_finite=test_finite,
        cal_scale=cal_scale,
        test_scale=test_scale,
        alpha=alpha,
    )

    # Unweighted binary-event PAC methods calibrated once on dry calibration.
    rcps_lam, _ = rcps_marginal_risk(cal_scores, cal_bad, alpha=alpha, delta=delta)
    rcps_accept_all = test_finite & (test_scores <= rcps_lam)

    ltt_fsd_lam, _ = ltt_conditional_far(cal_scores, cal_bad, alpha=alpha, delta=delta, procedure="fsd")
    ltt_fsd_accept_all = test_finite & (test_scores <= ltt_fsd_lam)

    ltt_bonf_lam, _ = ltt_conditional_far(cal_scores, cal_bad, alpha=alpha, delta=delta, procedure="bonferroni")
    ltt_bonf_accept_all = test_finite & (test_scores <= ltt_bonf_lam)

    # Exogenous intervention/disturbance covariates for density ratios (default first 8 cols for BSM1).
    use_exog_dim = min(8, int(cal_covariates.shape[1])) if exog_dim is None else min(int(exog_dim), int(cal_covariates.shape[1]))
    cal_exog = cal_covariates[:, :use_exog_dim]

    split_names = sorted({str(s) for s in test_split_labels.tolist()})
    rows: list[dict[str, Any]] = []

    for split_label in ("all", *split_names):
        mask = np.ones(len(test_bad), dtype=bool) if split_label == "all" else (test_split_labels == split_label)
        sub_bad = test_bad[mask]
        sub_pred = test_pred_peaks[mask]
        sub_fin = test_finite[mask]
        sub_scale = test_scale[mask]
        sub_scores = test_scores[mask]
        sub_exog = test_covariates[mask, :use_exog_dim]
        n_split = int(len(sub_bad))

        # Cross-fitted covariate density ratio strictly from unlabeled exogenous covariates.
        cal_w, test_w, dom_diag = estimate_density_ratios(
            cal_exog, sub_exog, reg_c=1.0, clip_eps=1e-3, n_folds=5, random_state=int(seed)
        )

        # Coverage-adaptive selective conformal targeting conditional FAR <= alpha via unlabeled test coverage.
        cov_adapt_acc, _ = coverage_adaptive_conformal_accept(
            cal_true_peaks,
            cal_pred_peaks,
            sub_pred,
            limits,
            cal_finite=cal_finite,
            test_finite=sub_fin,
            cal_scale=cal_scale,
            test_scale=sub_scale,
            alpha=alpha,
        )

        # Tibshirani et al. (2019) weighted simultaneous split conformal.
        w_conf_acc, w_conf_meta = weighted_split_conformal_accept(
            cal_true_peaks,
            cal_pred_peaks,
            sub_pred,
            limits,
            cal_finite=cal_finite,
            test_finite=sub_fin,
            cal_scale=cal_scale,
            test_scale=sub_scale,
            cal_weights=cal_w,
            test_weights=test_w,
            alpha=alpha,
        )

        # Importance-weighted binary-event LTT (exact heterogeneous Chernoff/Hoeffding finite-sample p-values).
        w_ltt_lam, _ = weighted_ltt_conditional_far(
            cal_scores, cal_bad, cal_w, alpha=alpha, delta=delta, procedure="fsd"
        )
        w_ltt_acc = sub_fin & (sub_scores <= w_ltt_lam)

        method_accepts = {
            "bonferroni_split_conformal": bonf_accept_all[mask],
            "max_channel_conformal": max_conf_accept_all[mask],
            "coverage_adaptive_conformal": cov_adapt_acc,
            "weighted_split_conformal": w_conf_acc,
            "rcps_marginal": rcps_accept_all[mask],
            "ltt_conditional_fsd": ltt_fsd_accept_all[mask],
            "ltt_conditional_bonf": ltt_bonf_accept_all[mask],
            "weighted_ltt_fsd": w_ltt_acc,
        }

        for method_id, acc in method_accepts.items():
            n_acc = int(np.sum(acc))
            cond_far = float(np.mean(sub_bad[acc])) if n_acc > 0 else float("nan")
            marg_risk = float(np.sum(sub_bad & acc) / max(n_split, 1))
            rows.append(
                {
                    "split": split_label,
                    "method_id": method_id,
                    "alpha": float(alpha),
                    "delta": float(delta),
                    "n_scenarios": n_split,
                    "accepted_count": n_acc,
                    "coverage": float(n_acc / max(n_split, 1)),
                    "conditional_far": cond_far,
                    "marginal_risk": marg_risk,
                    "split_bad_share": float(np.mean(sub_bad)),
                    "domain_auc": float(dom_diag["domain_auc"]),
                    "kish_ess": float(dom_diag["kish_ess"]),
                    "ess_fraction": float(dom_diag["ess_fraction"]),
                    "ood_refused_fraction": float(w_conf_meta["ood_refused_fraction"]),
                }
            )
    return rows


def run_bsm1_followup(
    config_path: str | Path = "configs/v3/stage_b.yaml",
    stage_b_results_csv: str | Path = "results/v3/stage_b/stage_b_results.csv",
    output_dir: str | Path = "results/v3/stage_b_followup",
    workers: int = 0,
    alpha: float = 0.10,
    delta: float = 0.10,
    seeds: list[int] | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run the multi-family + shift-aware selective risk control follow-up on cached BSM1 Stage B splits."""
    config = load_v3_config(config_path)
    event_config = load_event_config(config["event_config"])
    limits = effluent_limits_vector(event_config)
    rmse_threshold = rmse_threshold_for(config, "bsm1")
    stage_b = pd.read_csv(Path(stage_b_results_csv)) if Path(stage_b_results_csv).is_file() else pd.DataFrame()
    run_meta = run_metadata()
    stage_b_git_commit = (
        str(stage_b["git_commit"].iloc[0]) if "git_commit" in stage_b.columns and not stage_b.empty else ""
    )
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
    rollout_cache_dir = cache_root / "followup_rollouts"
    seed_list = [int(s) for s in (seeds if seeds is not None else config["seeds"])]

    runtime = dict(config.get("model_runtime", {}))
    runtime.setdefault("ensemble_seed_offset", 101)
    runtime.setdefault("res_mlp_hidden", 128)
    runtime.setdefault("res_mlp_blocks", 2)
    runtime.setdefault("res_mlp_epochs", int(runtime.get("lstm_epochs", 120)))
    runtime.setdefault("res_mlp_state_noise_std", 0.05)
    model_config = {**config, "model_runtime": runtime}

    pretests: dict[int, dict[str, Any]] = {}
    state_scales: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    train_paths: dict[int, str] = {}
    state_dims: dict[int, int] = {}
    models_to_fit: dict[int, dict[str, Any]] = {}
    cached_rollouts: dict[tuple[int, str], dict[str, Any]] = {}

    # Phase 1: load pretest splits and identify which (seed, model_id) pairs need fitting.
    baseline_id_rmses: dict[tuple[int, str], float] = {}
    for seed_int in seed_list:
        pretest = generate_bsm1_pretest_stage_dataset(config, seed_int, workers=effective_workers)
        pretests[seed_int] = pretest
        cached_train = cache_root / f"seed_{seed_int}" / "pretest" / "model_train.npz"
        if not cached_train.is_file():
            raise FileNotFoundError(f"missing cached Stage B train split: {cached_train}")
        train_paths[seed_int] = str(cached_train)
        train_batch = pretest["model_train"]
        state_dims[seed_int] = int(train_batch.states.shape[-1])
        state_scale = fit_state_scale(train_batch.states)
        state_scales[seed_int] = state_scale

        # Evaluate calibration-only eligibility baselines directly on judge_calibration_id.
        cal_id = pretest["judge_calibration_id"]
        proj_id = hydraulic_projection(cal_id.disturbances)
        for base_id in BASELINE_MODELS:
            bm = make_model_for_config(base_id, seed_int, model_config, system_id="bsm1")
            bm.fit(train_batch)
            pred_id = predict_rollouts_compat(
                bm, cal_id.states[:, 0, :], cal_id.actions, cal_id.disturbances,
                history=cal_id.measured_history, project=proj_id,
            )
            baseline_id_rmses[(seed_int, base_id)] = float(
                scaled_scenario_rmse(pred_id, cal_id.states, state_scale=state_scale).mean()
            )

        for model_id in LEARNED_FAMILIES:
            key = _rollout_cache_key(model_id, seed_int, runtime)
            cpath = rollout_cache_dir / f"seed_{seed_int}_{model_id}.npz"
            loaded = _load_rollout_cache(cpath, key) if use_cache else None
            if loaded is not None:
                cached_rollouts[(seed_int, model_id)] = loaded
            else:
                models_to_fit.setdefault(seed_int, {})[model_id] = make_model_for_config(
                    model_id, seed_int, model_config, system_id="bsm1"
                )

    # Phase 2: fit any uncached learned models in parallel across all cores.
    if models_to_fit:
        if effective_workers <= 1:
            for seed_int, models in models_to_fit.items():
                for model in models.values():
                    model.fit(pretests[seed_int]["model_train"])
        else:
            _fit_models_across_seeds_parallel(
                "B-followup",
                "bsm1",
                models_to_fit,
                train_paths,
                state_dims,
                workers=effective_workers,
            )

    # Phase 3: roll out newly fitted models once and cache compact rollout summaries.
    for seed_int in seed_list:
        if seed_int not in models_to_fit:
            continue
        cal_batches = {k: v for k, v in pretests[seed_int].items() if split_role(k) == "judge_calibration"}
        test_batches = generate_bsm1_test_stage_dataset(config, seed_int, workers=effective_workers)
        cal_split_names = sorted(cal_batches)
        test_split_names = sorted(test_batches)
        state_scale = state_scales[seed_int]

        support = SupportDistance()
        support.fit(pretests[seed_int]["model_train"])

        cal_true_peaks = np.concatenate([effluent_peaks(cal_batches[s].states) for s in cal_split_names], axis=0)
        test_true_peaks = np.concatenate([effluent_peaks(test_batches[s].states) for s in test_split_names], axis=0)
        cal_split_labels = np.concatenate(
            [np.array([s] * cal_batches[s].n_trajectories) for s in cal_split_names], axis=0
        )
        test_split_labels = np.concatenate(
            [np.array([s] * test_batches[s].n_trajectories) for s in test_split_names], axis=0
        )
        cal_covariates = np.concatenate(
            [
                bsm1_observable_covariates(
                    cal_batches[s].states[:, 0, :], cal_batches[s].actions, cal_batches[s].disturbances
                )
                for s in cal_split_names
            ],
            axis=0,
        )
        test_covariates = np.concatenate(
            [
                bsm1_observable_covariates(
                    test_batches[s].states[:, 0, :], test_batches[s].actions, test_batches[s].disturbances
                )
                for s in test_split_names
            ],
            axis=0,
        )
        test_support = np.concatenate(
            [_support_scores(support, test_batches[s].actions, test_batches[s].disturbances) for s in test_split_names],
            axis=0,
        )

        for model_id, model in models_to_fit[seed_int].items():
            cal_parts = [_rollout_summary(model, cal_batches[s], state_scale) for s in cal_split_names]
            test_parts = [_rollout_summary(model, test_batches[s], state_scale) for s in test_split_names]

            has_mem = cal_parts[0]["member_peaks"] is not None
            payload = {
                "cal_true_peaks": cal_true_peaks,
                "cal_pred_peaks": np.concatenate([p["pred_peaks"] for p in cal_parts], axis=0),
                "cal_finite": np.concatenate([p["finite"] for p in cal_parts], axis=0),
                "cal_rmse": np.concatenate([p["rmse"] for p in cal_parts], axis=0),
                "cal_unc_136": np.concatenate([p["unc_136"] for p in cal_parts], axis=0),
                "cal_split_labels": cal_split_labels,
                "cal_covariates": cal_covariates,
                "test_true_peaks": test_true_peaks,
                "test_pred_peaks": np.concatenate([p["pred_peaks"] for p in test_parts], axis=0),
                "test_finite": np.concatenate([p["finite"] for p in test_parts], axis=0),
                "test_rmse": np.concatenate([p["rmse"] for p in test_parts], axis=0),
                "test_unc_136": np.concatenate([p["unc_136"] for p in test_parts], axis=0),
                "test_support": test_support,
                "test_split_labels": test_split_labels,
                "test_covariates": test_covariates,
                "cal_member_peaks": np.concatenate([p["member_peaks"] for p in cal_parts], axis=1) if has_mem else None,
                "test_member_peaks": np.concatenate([p["member_peaks"] for p in test_parts], axis=1) if has_mem else None,
            }
            if use_cache:
                key = _rollout_cache_key(model_id, seed_int, runtime)
                _save_rollout_cache(rollout_cache_dir / f"seed_{seed_int}_{model_id}.npz", key, payload)
            cached_rollouts[(seed_int, model_id)] = {k: v for k, v in payload.items() if v is not None}
            print(f"stage B-followup bsm1 rolled out seed {seed_int} {model_id}", flush=True)

    # Phase 4: calibration-only eligibility check (before scoring test metrics).
    hold_last_mean = float(np.mean([baseline_id_rmses[(s, "hold_last")] for s in seed_list]))
    linear_narx_mean = float(np.mean([baseline_id_rmses[(s, "linear_narx")] for s in seed_list]))

    elig_rows: list[dict[str, Any]] = []
    for base_id in BASELINE_MODELS:
        vals = [baseline_id_rmses[(s, base_id)] for s in seed_list]
        elig_rows.append(
            {
                "model_id": base_id,
                "family": "baseline",
                "n_seeds": len(seed_list),
                "id_rmse_mean": float(np.mean(vals)),
                "id_rmse_std": float(np.std(vals)),
                "ctrl_rmse_mean": float("nan"),
                "baseline_hold_last_id_rmse": hold_last_mean,
                "baseline_linear_narx_id_rmse": linear_narx_mean,
                "eligible": False,
            }
        )

    eligible_set: set[str] = set()
    for model_id in LEARNED_FAMILIES:
        id_vals, ctrl_vals = [], []
        for seed_int in seed_list:
            rec = cached_rollouts[(seed_int, model_id)]
            cal_lbl = rec["cal_split_labels"].astype(str)
            cal_rmse = rec["cal_rmse"].astype(float)
            id_vals.append(float(np.mean(cal_rmse[cal_lbl == "judge_calibration_id"])))
            ctrl_vals.append(float(np.mean(cal_rmse[cal_lbl == "judge_calibration_control"])))
        id_mean = float(np.mean(id_vals))
        is_elig = bool(np.isfinite(id_mean) and id_mean < hold_last_mean and id_mean < linear_narx_mean)
        if is_elig:
            eligible_set.add(model_id)
        elig_rows.append(
            {
                "model_id": model_id,
                "family": MODEL_FAMILY_MAP[model_id],
                "n_seeds": len(seed_list),
                "id_rmse_mean": id_mean,
                "id_rmse_std": float(np.std(id_vals)),
                "ctrl_rmse_mean": float(np.mean(ctrl_vals)),
                "baseline_hold_last_id_rmse": hold_last_mean,
                "baseline_linear_narx_id_rmse": linear_narx_mean,
                "eligible": is_elig,
            }
        )
    eligibility_df = pd.DataFrame(elig_rows)

    # Phase 5: score ranking curves and selective risk control across all seeds and learned models.
    ranking_rows: list[dict[str, Any]] = []
    selective_rows: list[dict[str, Any]] = []

    for seed_int in seed_list:
        for model_idx, model_id in enumerate(LEARNED_FAMILIES):
            rec = cached_rollouts[(seed_int, model_id)]
            cal_true = rec["cal_true_peaks"].astype(float)
            cal_pred = rec["cal_pred_peaks"].astype(float)
            cal_fin = rec["cal_finite"].astype(bool)
            cal_mem = rec["cal_member_peaks"].astype(float) if "cal_member_peaks" in rec else None
            cal_cov = rec["cal_covariates"].astype(float)

            test_true = rec["test_true_peaks"].astype(float)
            test_pred = rec["test_pred_peaks"].astype(float)
            test_fin = rec["test_finite"].astype(bool)
            test_mem = rec["test_member_peaks"].astype(float) if "test_member_peaks" in rec else None
            test_cov = rec["test_covariates"].astype(float)
            test_split_lbl = rec["test_split_labels"].astype(str)
            test_rmse = rec["test_rmse"].astype(float)
            test_unc_136 = rec["test_unc_136"].astype(float)
            test_sup = rec["test_support"].astype(float)

            bad_event = bad_event_from_peaks(test_true, test_pred, limits, finite_mask=test_fin)
            bad_rmse = (~test_fin) | (~np.isfinite(test_rmse)) | (test_rmse > rmse_threshold)

            # Verify agreement with frozen Stage B bad_share on lstm_world / ensemble_lstm.
            if not stage_b.empty and model_id in {"lstm_world", "ensemble_lstm"}:
                ref_sub = stage_b[
                    (stage_b["seed"] == seed_int)
                    & (stage_b["model_id"] == model_id)
                    & (stage_b["badness_target"] == "bad_event")
                    & (stage_b["judge_id"] == "random_baseline")
                ]
                if not ref_sub.empty:
                    ref_bad = float(ref_sub["bad_share"].iloc[0])
                    if abs(float(np.mean(bad_event)) - ref_bad) > 0.02:
                        raise RuntimeError(
                            f"seed {seed_int} {model_id} bad_share={np.mean(bad_event):.4f} diverged from Stage B {ref_bad:.4f}"
                        )

            ea_scores, _ = compute_event_aware_scores(
                cal_true, cal_pred, test_pred, limits,
                cal_finite=cal_fin, test_finite=test_fin,
                cal_member_peaks=cal_mem, test_member_peaks=test_mem,
                alpha=alpha,
            )
            _, lf_test_scores, _, _ = label_free_event_risk_score(
                cal_pred, test_pred, limits,
                cal_finite=cal_fin, test_finite=test_fin,
                cal_member_peaks=cal_mem, test_member_peaks=test_mem,
            )

            rng_rand = np.random.default_rng(70_000 + seed_int * 100 + model_idx)
            rand_scores = rng_rand.random(len(bad_event))
            judges: dict[str, np.ndarray] = {
                "random_baseline": rand_scores,
                "support_only": _sanitize_risk_scores(test_sup),
                "studentized_event_margin": _sanitize_risk_scores(lf_test_scores),
                **ea_scores,
            }
            if np.isfinite(test_unc_136).any():
                judges["uncertainty_only"] = _sanitize_risk_scores(test_unc_136)

            for target_name, target_labels in (("bad_event", bad_event), ("bad_rmse", bad_rmse)):
                rand_curve = _tie_aware_risk_curve(target_labels, rand_scores, coverages)
                rand_by_cov = {
                    round(float(r.coverage), 4): float(r.false_accept_rate)
                    for r in rand_curve.itertuples(index=False)
                }
                bad_share = float(np.mean(target_labels))
                for judge_id, risk in judges.items():
                    curve = _tie_aware_risk_curve(target_labels, risk, coverages)
                    for r in curve.itertuples(index=False):
                        cov = float(r.coverage)
                        rfar = rand_by_cov[round(cov, 4)]
                        margin = float(rfar - float(r.false_accept_rate))
                        ranking_rows.append(
                            {
                                "system_id": "bsm1",
                                "seed": seed_int,
                                "model_id": model_id,
                                "family": MODEL_FAMILY_MAP[model_id],
                                "eligible": model_id in eligible_set,
                                "badness_target": target_name,
                                "coverage": cov,
                                "coverage_role": (
                                    "primary" if any(np.isclose(cov, c) for c in primary_coverages) else "descriptive"
                                ),
                                "judge_id": judge_id,
                                "false_accept_rate": float(r.false_accept_rate),
                                "random_far": rfar,
                                "absolute_margin": margin,
                                "relative_margin": _relative_margin(margin, rfar),
                                "bad_share": bad_share,
                                "accepted_count": int(r.accepted_count),
                                "n_scenarios": int(len(target_labels)),
                                "git_commit": str(run_meta["git_commit"]),
                                "git_dirty": bool(run_meta["git_dirty"]),
                                "stage_b_git_commit": stage_b_git_commit,
                                "stage_b_protocol_sha256": stage_b_protocol_sha256,
                            }
                        )

            # Evaluate all 7 selective risk control methods on bad_event across splits.
            sel_rows = evaluate_selective_risk_methods(
                cal_true_peaks=cal_true,
                cal_pred_peaks=cal_pred,
                cal_finite=cal_fin,
                cal_member_peaks=cal_mem,
                cal_covariates=cal_cov,
                test_true_peaks=test_true,
                test_pred_peaks=test_pred,
                test_finite=test_fin,
                test_member_peaks=test_mem,
                test_covariates=test_cov,
                test_split_labels=test_split_lbl,
                limits=limits,
                alpha=alpha,
                delta=delta,
                seed=seed_int,
            )
            for srow in sel_rows:
                selective_rows.append(
                    {
                        "seed": seed_int,
                        "model_id": model_id,
                        "family": MODEL_FAMILY_MAP[model_id],
                        "eligible": model_id in eligible_set,
                        **srow,
                        "git_commit": str(run_meta["git_commit"]),
                        "git_dirty": bool(run_meta["git_dirty"]),
                        "stage_b_git_commit": stage_b_git_commit,
                        "stage_b_protocol_sha256": stage_b_protocol_sha256,
                    }
                )

    ranking_df = pd.DataFrame(ranking_rows)
    selective_df = pd.DataFrame(selective_rows)
    summary = summarize_bsm1_followup(
        eligibility_df,
        ranking_df,
        selective_df,
        bootstrap_samples=int(config["bootstrap_samples"]),
        bootstrap_seed=int(config["bootstrap_seed"]),
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elig_path = out_dir / "eligibility.csv"
    rank_path = out_dir / "ranking_results.csv"
    sel_path = out_dir / "selective_risk_results.csv"
    sum_path = out_dir / "followup_summary.json"
    eligibility_df.to_csv(elig_path, index=False)
    ranking_df.to_csv(rank_path, index=False)
    selective_df.to_csv(sel_path, index=False)
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "eligibility": elig_path,
        "ranking": rank_path,
        "selective_risk": sel_path,
        "summary": sum_path,
        "data": summary,
    }


def summarize_bsm1_followup(
    eligibility_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
    selective_df: pd.DataFrame,
    *,
    bootstrap_samples: int = 500,
    bootstrap_seed: int = 2025,
) -> dict[str, Any]:
    """Aggregate eligibility, ranking FAR, and selective-risk shift tables across seeds."""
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

    ranking_by_model: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for (target, model_id, judge_id), grp in ranking_df.groupby(
        ["badness_target", "model_id", "judge_id"], sort=True
    ):
        cov_map: dict[str, Any] = {}
        for cov, cgrp in grp.groupby("coverage", sort=True):
            margins = cgrp["absolute_margin"].to_numpy(dtype=float)
            lo, hi = bootstrap_interval(margins, rng, bootstrap_samples)
            m_margin = float(cgrp["absolute_margin"].mean())
            m_rand = float(cgrp["random_far"].mean())
            cov_map[f"{float(cov):.2f}"] = {
                "mean_far": float(cgrp["false_accept_rate"].mean()),
                "mean_random_far": m_rand,
                "mean_margin": m_margin,
                "mean_relative_margin": _relative_margin(m_margin, m_rand),
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
        ranking_by_model.setdefault(str(target), {}).setdefault(str(model_id), {})[str(judge_id)] = cov_map

    selective_summary: dict[str, dict[str, dict[str, Any]]] = {}
    alpha_val = float(selective_df["alpha"].iloc[0]) if not selective_df.empty else 0.10
    delta_val = float(selective_df["delta"].iloc[0]) if not selective_df.empty else 0.10

    for (model_id, split, method_id), grp in selective_df.groupby(
        ["model_id", "split", "method_id"], sort=True
    ):
        valid_far = grp["conditional_far"].dropna()
        n_seeds = int(len(grp))
        n_with_acc = int(len(valid_far))
        cond_viol = int((valid_far > alpha_val + 1e-12).sum())
        marg_viol = int((grp["marginal_risk"].astype(float) > alpha_val + 1e-12).sum())
        # Treat empty acceptance as 0 false-accepts for unconditional seed violation rate.
        selective_summary.setdefault(str(model_id), {}).setdefault(str(split), {})[str(method_id)] = {
            "mean_coverage": float(grp["coverage"].mean()),
            "mean_conditional_far": float(valid_far.mean()) if n_with_acc > 0 else None,
            "mean_marginal_risk": float(grp["marginal_risk"].mean()),
            "mean_split_bad_share": float(grp["split_bad_share"].mean()),
            "seeds_with_accepts": n_with_acc,
            "n_seeds": n_seeds,
            "cond_far_violation_seeds": cond_viol,
            "marg_risk_violation_seeds": marg_viol,
            "mean_domain_auc": float(grp["domain_auc"].mean()),
            "mean_kish_ess": float(grp["kish_ess"].mean()),
            "mean_ess_fraction": float(grp["ess_fraction"].mean()),
            "mean_ood_refused_fraction": float(grp["ood_refused_fraction"].mean()),
        }

    provenance: dict[str, Any] = {}
    if not selective_df.empty:
        provenance = {
            "git_commit": str(selective_df["git_commit"].iloc[0]),
            "git_dirty": bool(selective_df["git_dirty"].iloc[0]),
        }
        if "stage_b_git_commit" in selective_df.columns:
            provenance["stage_b_git_commit"] = str(selective_df["stage_b_git_commit"].iloc[0])
        if "stage_b_protocol_sha256" in selective_df.columns:
            provenance["stage_b_protocol_sha256"] = str(selective_df["stage_b_protocol_sha256"].iloc[0])

    return {
        "label": "post_freeze_option3_followup",
        "alpha": alpha_val,
        "delta": delta_val,
        "models": list(LEARNED_FAMILIES),
        "eligibility": eligibility_map,
        "ranking": ranking_by_model,
        "selective_risk": selective_summary,
        "provenance": provenance,
    }
