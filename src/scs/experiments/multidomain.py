"""Multi-domain partially-observed counterfactual refusal benchmark runner.

Runs the exact same multi-family eligibility, ranking FAR, and 8-method selective-risk
protocol used in the BSM1 follow-up on additional physical domains with genuine partial
observability and signed upper/lower safety limits:
- ``uva_padova``: FDA-accepted 13-state Type 1 Diabetes simulator (1D CGM observed,
  clinical hypo ``< 70`` / hyper ``> 180 mg/dL`` limits, disjoint held-out virtual patients).
- ``pybamm_battery``: PyBaMM SPMe + lumped-thermal Chen2020 Li-ion cell (3D ``[V, T, eta]``
  observed, electrochemical over-voltage ``> 4.20 V`` / over-temp ``> 313.15 K`` /
  Li-plating ``< 0.0 V`` limits, fast-charge & cold-aged shifts).

Outputs under ``results/v3/<system_id>/``:
- ``eligibility.csv``
- ``ranking_results.csv``
- ``selective_risk_results.csv``
- ``summary.json``
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scs.experiments.bsm1_followup import (
    BASELINE_MODELS,
    LEARNED_FAMILIES,
    MODEL_FAMILY_MAP,
    _load_rollout_cache,
    _save_rollout_cache,
    evaluate_selective_risk_methods,
    summarize_bsm1_followup,
)
from scs.experiments.event_aware import bad_event_from_peaks, compute_event_aware_scores
from scs.experiments.registry import make_model_for_config, split_role
from scs.experiments.selective_risk import label_free_event_risk_score
from scs.experiments.v3 import (
    _fit_models_across_seeds_parallel,
    _relative_margin,
    _sanitize_risk_scores,
    _support_scores,
    _tie_aware_risk_curve,
    fit_state_scale,
    run_metadata,
    scaled_scenario_rmse,
)
from scs.models.base import predict_rollouts_compat
from scs.parallel import resolve_workers
from scs.validators.support import SupportDistance

PRIMARY_COVERAGES = (0.05, 0.10)
DESCRIPTIVE_COVERAGES = (0.20, 0.30, 0.50, 0.70, 0.80, 0.90)
ALL_COVERAGES = PRIMARY_COVERAGES + DESCRIPTIVE_COVERAGES


def get_domain_spec(system_id: str) -> dict[str, Any]:
    """Return domain-specific simulator, safety-limit contract, and model runtime settings."""
    if system_id == "uva_padova":
        from scs.systems import uva_padova as up

        return {
            "system_id": "uva_padova",
            "default_cache_dir": Path("results/v3/uva_padova_cache"),
            "default_output_dir": Path("results/v3/uva_padova"),
            "channel_names": list(up.SAFETY_CHANNEL_NAMES),
            "limits": up.SAFETY_LIMITS.copy(),
            "directions": up.SAFETY_DIRECTIONS.copy(),
            "channel_scales": up.SAFETY_CHANNEL_SCALES.copy(),
            "extrema_fn": up.uva_padova_safety_extrema,
            "covariates_fn": up.uva_padova_exogenous_covariates,
            "exog_dim": 9,
            "rmse_threshold": 0.65,
            "generate_fn": lambda seed, cache_dir, workers, **kw: up.generate_uva_padova_dataset(
                seed=seed, cache_dir=cache_dir, **kw
            ),
            "runtime": {
                "use_history": True,
                "lag_steps": 8,
                "lstm_epochs": 100,
                "lstm_hidden": 64,
                "lstm_layers": 2,
                "res_mlp_hidden": 128,
                "res_mlp_blocks": 2,
                "res_mlp_epochs": 100,
                "res_mlp_state_noise_std": 0.03,
                "ensemble_members": 5,
                "ensemble_seed_offset": 101,
                "early_stopping": True,
                "validation_fraction": 0.15,
                "validation_gap": 0,
                "check_every": 5,
                "patience": 4,
            },
        }
    if system_id == "pybamm_battery":
        from scs.systems import pybamm_battery as pb

        return {
            "system_id": "pybamm_battery",
            "default_cache_dir": Path("results/v3/pybamm_cache"),
            "default_output_dir": Path("results/v3/pybamm_battery"),
            "channel_names": list(pb.SAFETY_CHANNEL_NAMES),
            "limits": pb.SAFETY_LIMITS.copy(),
            "directions": pb.SAFETY_DIRECTIONS.copy(),
            "channel_scales": pb.SAFETY_CHANNEL_SCALES.copy(),
            "extrema_fn": pb.pybamm_safety_extrema,
            "covariates_fn": pb.pybamm_exogenous_covariates,
            "exog_dim": 6,
            "rmse_threshold": 0.45,
            "generate_fn": lambda seed, cache_dir, workers, **kw: pb.generate_pybamm_battery_dataset(
                seed=seed, cache_dir=cache_dir, workers=workers, **kw
            ),
            "runtime": {
                "use_history": True,
                "lag_steps": 6,
                "lstm_epochs": 100,
                "lstm_hidden": 64,
                "lstm_layers": 2,
                "res_mlp_hidden": 128,
                "res_mlp_blocks": 2,
                "res_mlp_epochs": 100,
                "res_mlp_state_noise_std": 0.02,
                "ensemble_members": 5,
                "ensemble_seed_offset": 101,
                "early_stopping": True,
                "validation_fraction": 0.15,
                "validation_gap": 0,
                "check_every": 5,
                "patience": 4,
            },
        }
    raise ValueError(f"unsupported multidomain system_id: {system_id!r}")


def _domain_rollout_summary(
    model: Any,
    batch: Any,
    state_scale: tuple[np.ndarray, np.ndarray],
    extrema_fn,
) -> dict[str, Any]:
    initial = batch.states[:, 0, :]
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
                )
                for member in members
            ],
            axis=0,
        )
        mean_pred = np.mean(member_preds, axis=0)
        finite = np.isfinite(mean_pred).all(axis=(1, 2)) & np.isfinite(member_preds).all(axis=(0, 2, 3))
        rmse = scaled_scenario_rmse(mean_pred, batch.states, state_scale=state_scale)
        scaled_members = member_preds[..., active] / std
        unc_full = np.mean(np.std(scaled_members, axis=0), axis=(1, 2))
        return {
            "pred_peaks": extrema_fn(mean_pred),
            "member_peaks": extrema_fn(member_preds),
            "finite": finite,
            "rmse": rmse,
            "unc_full": unc_full,
        }
    pred = predict_rollouts_compat(
        model,
        initial,
        batch.actions,
        batch.disturbances,
        history=batch.measured_history,
    )
    finite = np.isfinite(pred).all(axis=(1, 2))
    rmse = scaled_scenario_rmse(pred, batch.states, state_scale=state_scale)
    return {
        "pred_peaks": extrema_fn(pred),
        "member_peaks": None,
        "finite": finite,
        "rmse": rmse,
        "unc_full": np.full(batch.n_trajectories, np.nan, dtype=float),
    }


def _cache_key(system_id: str, model_id: str, seed: int, runtime: dict[str, Any], data_kwargs: dict[str, Any]) -> str:
    payload = {
        "system_id": system_id,
        "model_id": model_id,
        "seed": int(seed),
        "runtime": runtime,
        "data_kwargs": data_kwargs,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def run_multidomain_benchmark(
    system_id: str,
    *,
    seeds: list[int] | None = None,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    workers: int = 0,
    alpha: float = 0.10,
    delta: float = 0.10,
    use_cache: bool = True,
    runtime_overrides: dict[str, Any] | None = None,
    data_kwargs: dict[str, Any] | None = None,
    bootstrap_samples: int = 500,
    bootstrap_seed: int = 2025,
) -> dict[str, Any]:
    """Run calibration eligibility, ranking FAR, and selective-risk control on ``system_id``."""
    spec = get_domain_spec(system_id)
    runtime = dict(spec["runtime"])
    if runtime_overrides:
        runtime.update(runtime_overrides)
    model_config = {"systems": [system_id], "model_runtime": runtime}
    d_kwargs = dict(data_kwargs or {})

    seed_list = [int(s) for s in (seeds if seeds is not None else list(range(10)))]
    effective_workers = resolve_workers(workers)
    cache_root = Path(cache_dir) if cache_dir is not None else Path(spec["default_cache_dir"])
    out_dir = Path(output_dir) if output_dir is not None else Path(spec["default_output_dir"])
    rollout_cache_dir = cache_root / "rollouts"

    limits = spec["limits"]
    directions = spec["directions"]
    channel_scales = spec["channel_scales"]
    extrema_fn = spec["extrema_fn"]
    covariates_fn = spec["covariates_fn"]
    exog_dim = int(spec["exog_dim"])
    rmse_threshold = float(spec["rmse_threshold"])
    run_meta = run_metadata()

    datasets: dict[int, dict[str, Any]] = {}
    state_scales: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    train_paths: dict[int, str] = {}
    state_dims: dict[int, int] = {}
    models_to_fit: dict[int, dict[str, Any]] = {}
    cached_rollouts: dict[tuple[int, str], dict[str, Any]] = {}
    baseline_id_rmses: dict[tuple[int, str], float] = {}

    # Phase 1: generate/load independent episode splits and evaluate eligibility baselines on cal_id.
    for seed_int in seed_list:
        ds = spec["generate_fn"](
            seed=seed_int,
            cache_dir=cache_root if use_cache else None,
            workers=effective_workers,
            **d_kwargs,
        )
        datasets[seed_int] = ds
        train_batch = ds["model_train"]
        state_dims[seed_int] = int(train_batch.states.shape[-1])
        state_scale = fit_state_scale(train_batch.states)
        state_scales[seed_int] = state_scale
        if use_cache:
            train_paths[seed_int] = str(cache_root / f"seed_{seed_int}" / "model_train.npz")

        cal_id = ds["judge_calibration_id"]
        for base_id in BASELINE_MODELS:
            bm = make_model_for_config(base_id, seed_int, model_config, system_id=system_id)
            bm.fit(train_batch)
            pred_id = predict_rollouts_compat(
                bm, cal_id.states[:, 0, :], cal_id.actions, cal_id.disturbances, history=cal_id.measured_history
            )
            baseline_id_rmses[(seed_int, base_id)] = float(
                scaled_scenario_rmse(pred_id, cal_id.states, state_scale=state_scale).mean()
            )

        for model_id in LEARNED_FAMILIES:
            key = _cache_key(system_id, model_id, seed_int, runtime, d_kwargs)
            cpath = rollout_cache_dir / f"seed_{seed_int}_{model_id}.npz"
            loaded = _load_rollout_cache(cpath, key) if use_cache else None
            if loaded is not None:
                cached_rollouts[(seed_int, model_id)] = loaded
            else:
                models_to_fit.setdefault(seed_int, {})[model_id] = make_model_for_config(
                    model_id, seed_int, model_config, system_id=system_id
                )

    # Phase 2: fit all uncached learned models in parallel across cores.
    if models_to_fit:
        if effective_workers <= 1 or not use_cache:
            for seed_int, models in models_to_fit.items():
                for model in models.values():
                    model.fit(datasets[seed_int]["model_train"])
        else:
            _fit_models_across_seeds_parallel(
                f"multidomain-{system_id}",
                system_id,
                models_to_fit,
                train_paths,
                state_dims,
                workers=effective_workers,
            )

    # Phase 3: roll out newly fitted models and cache compact rollout summaries.
    for seed_int in seed_list:
        if seed_int not in models_to_fit:
            continue
        ds = datasets[seed_int]
        cal_batches = {k: v for k, v in ds.items() if split_role(k) == "judge_calibration"}
        test_batches = {k: v for k, v in ds.items() if split_role(k) == "judge_test"}
        cal_split_names = sorted(cal_batches)
        test_split_names = sorted(test_batches)
        state_scale = state_scales[seed_int]

        support = SupportDistance()
        support.fit(ds["model_train"])

        cal_true_peaks = np.concatenate([extrema_fn(cal_batches[s].states) for s in cal_split_names], axis=0)
        test_true_peaks = np.concatenate([extrema_fn(test_batches[s].states) for s in test_split_names], axis=0)
        cal_split_labels = np.concatenate(
            [np.array([s] * cal_batches[s].n_trajectories) for s in cal_split_names], axis=0
        )
        test_split_labels = np.concatenate(
            [np.array([s] * test_batches[s].n_trajectories) for s in test_split_names], axis=0
        )
        cal_covariates = np.concatenate(
            [covariates_fn(cal_batches[s].actions, cal_batches[s].disturbances) for s in cal_split_names], axis=0
        )
        test_covariates = np.concatenate(
            [covariates_fn(test_batches[s].actions, test_batches[s].disturbances) for s in test_split_names], axis=0
        )
        test_support = np.concatenate(
            [_support_scores(support, test_batches[s].actions, test_batches[s].disturbances) for s in test_split_names],
            axis=0,
        )

        for model_id, model in models_to_fit[seed_int].items():
            cal_parts = [_domain_rollout_summary(model, cal_batches[s], state_scale, extrema_fn) for s in cal_split_names]
            test_parts = [_domain_rollout_summary(model, test_batches[s], state_scale, extrema_fn) for s in test_split_names]
            has_mem = cal_parts[0]["member_peaks"] is not None
            payload = {
                "cal_true_peaks": cal_true_peaks,
                "cal_pred_peaks": np.concatenate([p["pred_peaks"] for p in cal_parts], axis=0),
                "cal_finite": np.concatenate([p["finite"] for p in cal_parts], axis=0),
                "cal_rmse": np.concatenate([p["rmse"] for p in cal_parts], axis=0),
                "cal_unc_full": np.concatenate([p["unc_full"] for p in cal_parts], axis=0),
                "cal_split_labels": cal_split_labels,
                "cal_covariates": cal_covariates,
                "test_true_peaks": test_true_peaks,
                "test_pred_peaks": np.concatenate([p["pred_peaks"] for p in test_parts], axis=0),
                "test_finite": np.concatenate([p["finite"] for p in test_parts], axis=0),
                "test_rmse": np.concatenate([p["rmse"] for p in test_parts], axis=0),
                "test_unc_full": np.concatenate([p["unc_full"] for p in test_parts], axis=0),
                "test_support": test_support,
                "test_split_labels": test_split_labels,
                "test_covariates": test_covariates,
                "cal_member_peaks": np.concatenate([p["member_peaks"] for p in cal_parts], axis=1) if has_mem else None,
                "test_member_peaks": np.concatenate([p["member_peaks"] for p in test_parts], axis=1) if has_mem else None,
            }
            if use_cache:
                key = _cache_key(system_id, model_id, seed_int, runtime, d_kwargs)
                _save_rollout_cache(rollout_cache_dir / f"seed_{seed_int}_{model_id}.npz", key, payload)
            cached_rollouts[(seed_int, model_id)] = {k: v for k, v in payload.items() if v is not None}
            print(f"multidomain {system_id} rolled out seed {seed_int} {model_id}", flush=True)

    # Phase 4: calibration-only eligibility check.
    hold_last_mean = float(np.mean([baseline_id_rmses[(s, "hold_last")] for s in seed_list]))
    linear_narx_mean = float(np.mean([baseline_id_rmses[(s, "linear_narx")] for s in seed_list]))

    elig_rows: list[dict[str, Any]] = []
    for base_id in BASELINE_MODELS:
        vals = [baseline_id_rmses[(s, base_id)] for s in seed_list]
        elig_rows.append(
            {
                "system_id": system_id,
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
                "system_id": system_id,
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

    # Phase 5: score ranking curves and all 8 selective-risk calibrators across seeds and splits.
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
            test_unc_full = rec["test_unc_full"].astype(float)
            test_sup = rec["test_support"].astype(float)

            bad_event = bad_event_from_peaks(
                test_true, test_pred, limits, finite_mask=test_fin, directions=directions
            )
            bad_rmse = (~test_fin) | (~np.isfinite(test_rmse)) | (test_rmse > rmse_threshold)

            ea_scores, _ = compute_event_aware_scores(
                cal_true,
                cal_pred,
                test_pred,
                limits,
                cal_finite=cal_fin,
                test_finite=test_fin,
                cal_member_peaks=cal_mem,
                test_member_peaks=test_mem,
                alpha=alpha,
                directions=directions,
                channel_scales=channel_scales,
            )
            _, lf_test_scores, _, _ = label_free_event_risk_score(
                cal_pred,
                test_pred,
                limits,
                cal_finite=cal_fin,
                test_finite=test_fin,
                cal_member_peaks=cal_mem,
                test_member_peaks=test_mem,
                channel_scales=channel_scales,
            )

            rng_rand = np.random.default_rng(80_000 + seed_int * 100 + model_idx)
            rand_scores = rng_rand.random(len(bad_event))
            judges: dict[str, np.ndarray] = {
                "random_baseline": rand_scores,
                "support_only": _sanitize_risk_scores(test_sup),
                "studentized_event_margin": _sanitize_risk_scores(lf_test_scores),
                **ea_scores,
            }
            if np.isfinite(test_unc_full).any():
                judges["uncertainty_only"] = _sanitize_risk_scores(test_unc_full)

            for target_name, target_labels in (("bad_event", bad_event), ("bad_rmse", bad_rmse)):
                rand_curve = _tie_aware_risk_curve(target_labels, rand_scores, list(ALL_COVERAGES))
                rand_by_cov = {
                    round(float(r.coverage), 4): float(r.false_accept_rate)
                    for r in rand_curve.itertuples(index=False)
                }
                bad_share = float(np.mean(target_labels))
                for judge_id, risk in judges.items():
                    curve = _tie_aware_risk_curve(target_labels, risk, list(ALL_COVERAGES))
                    for r in curve.itertuples(index=False):
                        cov = float(r.coverage)
                        rfar = rand_by_cov[round(cov, 4)]
                        margin = float(rfar - float(r.false_accept_rate))
                        ranking_rows.append(
                            {
                                "system_id": system_id,
                                "seed": seed_int,
                                "model_id": model_id,
                                "family": MODEL_FAMILY_MAP[model_id],
                                "eligible": model_id in eligible_set,
                                "badness_target": target_name,
                                "coverage": cov,
                                "coverage_role": (
                                    "primary" if any(np.isclose(cov, c) for c in PRIMARY_COVERAGES) else "descriptive"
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
                            }
                        )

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
                directions=directions,
                channel_scales=channel_scales,
                exog_dim=exog_dim,
            )
            for srow in sel_rows:
                selective_rows.append(
                    {
                        "system_id": system_id,
                        "seed": seed_int,
                        "model_id": model_id,
                        "family": MODEL_FAMILY_MAP[model_id],
                        "eligible": model_id in eligible_set,
                        **srow,
                        "git_commit": str(run_meta["git_commit"]),
                        "git_dirty": bool(run_meta["git_dirty"]),
                    }
                )

    ranking_df = pd.DataFrame(ranking_rows)
    selective_df = pd.DataFrame(selective_rows)
    summary = summarize_bsm1_followup(
        eligibility_df,
        ranking_df,
        selective_df,
        bootstrap_samples=int(bootstrap_samples),
        bootstrap_seed=int(bootstrap_seed),
    )
    summary["label"] = f"multidomain_{system_id}"
    summary["system_id"] = system_id
    summary["safety_channels"] = spec["channel_names"]
    summary["safety_limits"] = limits.tolist()
    summary["safety_directions"] = directions.tolist()
    summary["rmse_threshold"] = rmse_threshold

    out_dir.mkdir(parents=True, exist_ok=True)
    elig_path = out_dir / "eligibility.csv"
    rank_path = out_dir / "ranking_results.csv"
    sel_path = out_dir / "selective_risk_results.csv"
    sum_path = out_dir / "summary.json"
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
