"""v4.0 Track A exploratory spike runner (Option A + small JEPA) and Gate G1-G4 evaluator."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
import yaml

from scs.experiments.registry import split_overlap_report
from scs.judges import (
    ActionSupportJudge,
    CalibrationSelectedRanker,
    EpistemicUncertaintyJudge,
    EventProbMarginJudge,
    JudgeContext,
    LatentOODMahalanobisJudge,
    RandomJudge,
    StateActionSupportJudge,
    tie_aware_risk_curve,
)
from scs.models.base import RolloutArtifacts, predict_artifacts_compat
from scs.models.ensemble_mlp import EnsembleMLPModel
from scs.models.hold_last import HoldLastModel
from scs.models.linear_narx import LinearNARXModel
from scs.models.logistic_event import LogisticEventBaseline
from scs.parallel import configure_worker_threads, resolve_workers
from scs.systems.base import TrajectoryBatch


def _concat_batches(batches: list[TrajectoryBatch], split: str) -> TrajectoryBatch:
    if not batches:
        raise ValueError("at least one batch is required")
    states = np.concatenate([b.states for b in batches], axis=0)
    actions = np.concatenate([b.actions for b in batches], axis=0)
    disturbances = np.concatenate([b.disturbances for b in batches], axis=0)
    scenario_type: list[str] = []
    for b in batches:
        scenario_type.extend(b.scenario_type)
    measured_history = (
        np.concatenate([b.measured_history for b in batches], axis=0)
        if all(b.measured_history is not None for b in batches)
        else None
    )
    event_labels = (
        np.concatenate([b.event_labels for b in batches], axis=0)
        if all(b.event_labels is not None for b in batches)
        else None
    )
    step_events = (
        np.concatenate([b.step_events for b in batches], axis=0)
        if all(b.step_events is not None for b in batches)
        else None
    )
    return TrajectoryBatch(
        states=states,
        actions=actions,
        disturbances=disturbances,
        scenario_type=scenario_type,
        split=split,
        system_id=batches[0].system_id,
        measured_history=measured_history,
        event_labels=event_labels,
        event_names=batches[0].event_names,
        step_events=step_events,
    )


def _fit_channel_scale(states: np.ndarray, mask: np.ndarray | None = None, floor: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(states, dtype=float)
    std = arr.reshape(-1, arr.shape[-1]).std(axis=0)
    active = std >= float(floor)
    if mask is not None:
        active = active & np.asarray(mask, dtype=bool)
    if not np.any(active):
        raise RuntimeError("no active channels available for state scaling")
    return active, std[active]


def _scaled_rmse(predicted: np.ndarray, true: np.ndarray, scale: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    active, std = scale
    diff = (np.asarray(predicted, dtype=float)[..., active] - np.asarray(true, dtype=float)[..., active]) / std
    per_row = np.sqrt(np.mean(diff**2, axis=(1, 2)))
    nonfinite = ~np.isfinite(predicted).all(axis=(1, 2))
    return np.where(nonfinite, np.inf, per_row)


def derive_bad_rmse_threshold(id_rmses_by_model: dict[str, np.ndarray], min_multiple: int = 2) -> tuple[float, int]:
    """Calibration-only k * p99 threshold rule carried from v3 Stage B.

    Chooses the smallest integer multiple ``k >= min_multiple`` of the best model's 99th-percentile
    ID calibration RMSE such that ``k * p99`` is at least the maximum ID calibration RMSE across all
    models in ``id_rmses_by_model``.
    """
    if not id_rmses_by_model:
        raise ValueError("at least one reconstructive model is required to derive bad_rmse threshold")
    best_model = min(id_rmses_by_model, key=lambda m: float(np.mean(id_rmses_by_model[m])))
    p99 = float(np.percentile(id_rmses_by_model[best_model], 99))
    max_id = max(float(np.max(vals)) for vals in id_rmses_by_model.values())
    if p99 <= 1e-12:
        return max(max_id, 1e-3), int(min_multiple)
    mult = max(int(min_multiple), int(math.ceil(max_id / p99)))
    return float(mult * p99), mult


def _event_metrics(true_bits: np.ndarray, pred_bits: np.ndarray, pred_probs: np.ndarray | None) -> dict[str, float]:
    y_true = np.any(np.asarray(true_bits, dtype=bool), axis=1).astype(int)
    y_pred = np.any(np.asarray(pred_bits, dtype=bool), axis=1).astype(int)
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float(np.mean(y_true == y_pred))
    brier = float("nan")
    auroc = float("nan")
    if pred_probs is not None:
        probs = np.max(np.clip(np.asarray(pred_probs, dtype=float), 0.0, 1.0), axis=1)
        brier = float(brier_score_loss(y_true, probs))
        auroc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    return {"balanced_accuracy": bal_acc, "brier": brier, "auroc": auroc}


def _default_v4_model_factory(model_id: str, seed: int, config: dict[str, Any]):
    runtime = config.get("model_runtime", {})
    n_members = int(runtime.get("ensemble_members", 5))
    if model_id == "hold_last":
        return HoldLastModel()
    if model_id == "linear_narx":
        return LinearNARXModel()
    if model_id == "logistic_event_baseline":
        return LogisticEventBaseline(random_state=seed)
    if model_id == "ensemble_mlp":
        hidden = tuple(int(v) for v in runtime.get("mlp_hidden", [64, 64]))
        return EnsembleMLPModel(
            random_state=seed,
            n_members=n_members,
            max_iter=int(runtime.get("mlp_max_iter", 200)),
            seed_offset=101,
            hidden_layer_sizes=hidden,
        )
    if model_id == "rssm_v4_ensemble":
        from scs.models.rssm_v4 import SharedEncoderRSSMEnsemble

        return SharedEncoderRSSMEnsemble(
            random_state=seed,
            n_members=n_members,
            latent_dim=int(runtime.get("latent_dim", 16)),
            hidden_dim=int(runtime.get("hidden_dim", 64)),
            epochs=int(runtime.get("rssm_epochs", 60)),
            rollout_horizon=int(runtime.get("rollout_horizon", 8)),
            batch_size=int(runtime.get("batch_size", 32)),
        )
    if model_id == "jepa_latent":
        from scs.models.jepa_world import LatentJEPAModel

        return LatentJEPAModel(
            random_state=seed,
            n_members=n_members,
            latent_dim=int(runtime.get("latent_dim", 16)),
            hidden_dim=int(runtime.get("hidden_dim", 64)),
            epochs=int(runtime.get("jepa_epochs", 60)),
            probe_epochs=int(runtime.get("jepa_probe_epochs", 50)),
            rollout_horizon=int(runtime.get("rollout_horizon", 8)),
            batch_size=int(runtime.get("batch_size", 32)),
        )
    raise ValueError(f"unsupported v4 model_id: {model_id}")


def _init_fit_worker() -> None:
    configure_worker_threads(configure_torch=True)


def _fit_model_task(payload: tuple[int, str, TrajectoryBatch, dict[str, Any]]) -> tuple[int, str, object, float]:
    seed, model_id, train_batch, config = payload
    t0 = time.perf_counter()
    model = _default_v4_model_factory(model_id, seed, config)
    model.fit(train_batch)
    return seed, model_id, model, float(time.perf_counter() - t0)


def _encode_if_supported(model: object, batch: TrajectoryBatch) -> np.ndarray | None:
    if hasattr(model, "encode_trajectories"):
        return np.asarray(model.encode_trajectories(batch), dtype=float)
    return None


def _compute_target_labels(
    target: str,
    batch: TrajectoryBatch,
    artifacts: RolloutArtifacts,
    phys_scale: tuple[np.ndarray, np.ndarray],
    rmse_threshold: float | None,
) -> np.ndarray | None:
    if target == "bad_rmse":
        if artifacts.states is None or rmse_threshold is None:
            return None
        rmses = _scaled_rmse(artifacts.states, batch.states, phys_scale)
        return ((~np.isfinite(rmses)) | (rmses > float(rmse_threshold))).astype(bool)
    if batch.event_labels is None or artifacts.event_preds is None:
        return None
    true_ev = np.asarray(batch.event_labels, dtype=bool)
    pred_ev = np.asarray(artifacts.event_preds, dtype=bool)
    if target == "bad_event":
        if artifacts.states is not None:
            nonfinite = ~np.isfinite(artifacts.states).all(axis=(1, 2))
            return (np.any(true_ev != pred_ev, axis=1) | nonfinite).astype(bool)
        return np.any(true_ev != pred_ev, axis=1).astype(bool)
    if target == "false_safe_event":
        return np.any(true_ev & (~pred_ev), axis=1).astype(bool)
    raise ValueError(f"unknown badness target: {target}")


def evaluate_v4_gates(
    results: pd.DataFrame,
    eligibility: pd.DataFrame,
    *,
    runtime_seconds: float,
    cpu_budget_seconds: float = 1800.0,
) -> dict[str, Any]:
    """Evaluate quantitative Expansion Gates G1-G4 verbatim from ``docs/v4/design.md``."""
    rec_elig = eligibility[(eligibility["kind"] == "reconstructive") & (eligibility["eligible"] == True)]
    lat_elig = eligibility[(eligibility["kind"] == "latent") & (eligibility["eligible"] == True)]
    g1_pass = bool(len(rec_elig) >= 1 and len(lat_elig) >= 1)

    elig_results = results[results["eligible"] == True]
    pb_ev = elig_results[(elig_results["pool"] == "pool_boundary") & (elig_results["badness_target"] == "bad_event")]
    bad_share_pb = float(pb_ev["bad_share"].mean()) if not pb_ev.empty else float("nan")
    sup_10 = float(pb_ev[(pb_ev["judge_id"] == "support_only") & (np.isclose(pb_ev["coverage"], 0.10))]["false_accept_rate"].mean()) if not pb_ev.empty else float("nan")
    sup_25 = float(pb_ev[(pb_ev["judge_id"] == "support_only") & (np.isclose(pb_ev["coverage"], 0.25))]["false_accept_rate"].mean()) if not pb_ev.empty else float("nan")
    g2_pass = bool(
        np.isfinite(bad_share_pb)
        and 0.15 <= bad_share_pb <= 0.60
        and np.isfinite(sup_10)
        and np.isfinite(sup_25)
        and sup_10 >= 0.05
        and sup_25 >= 0.05
    )

    # G3(a): latent_ood_mahalanobis or uncertainty_only beats support_only by >= 0.05 on pool_boundary
    # at 0.10 or 0.25 coverage with consistent sign across all seeds
    g3a = False
    g3a_best_gain = -float("inf")
    g3a_winner = None
    seeds = sorted(elig_results["seed"].unique().tolist()) if not elig_results.empty else []
    for judge_id in ("latent_ood_mahalanobis", "uncertainty_only"):
        for cov in (0.10, 0.25):
            sub_j = pb_ev[(pb_ev["judge_id"] == judge_id) & (np.isclose(pb_ev["coverage"], cov))]
            if sub_j.empty:
                continue
            models_j = set(sub_j["model_id"].unique())
            sub_s = pb_ev[(pb_ev["judge_id"] == "support_only") & (np.isclose(pb_ev["coverage"], cov)) & (pb_ev["model_id"].isin(models_j))]
            if sub_s.empty:
                continue
            seed_gains = []
            for s in seeds:
                mj = sub_j[sub_j["seed"] == s]["false_accept_rate"].mean()
                ms = sub_s[sub_s["seed"] == s]["false_accept_rate"].mean()
                if np.isfinite(mj) and np.isfinite(ms):
                    seed_gains.append(float(ms - mj))
            if len(seed_gains) == len(seeds) and seed_gains:
                mean_gain = float(np.mean(seed_gains))
                if mean_gain > g3a_best_gain:
                    g3a_best_gain = mean_gain
                    g3a_winner = f"{judge_id}@{cov}"
                if mean_gain >= 0.05 and all(g > 0.0 for g in seed_gains):
                    g3a = True

    # G3(b): best eligible reconstructive model vs jepa_latent diverge by >= 0.05 FAR on bad_event (0.10/0.25)
    g3b = False
    g3b_max_gap = 0.0
    if len(rec_elig) >= 1 and len(lat_elig) >= 1:
        best_rec_id = str(rec_elig.sort_values("id_rmse").iloc[0]["model_id"]) if "id_rmse" in rec_elig.columns else str(rec_elig.iloc[0]["model_id"])
        jepa_id = str(lat_elig.iloc[0]["model_id"])
        for cov in (0.10, 0.25):
            for judge_id in ("calibration_selected_ranker", "uncertainty_only", "latent_ood_mahalanobis", "event_prob_margin"):
                r_df = pb_ev[(pb_ev["model_id"] == best_rec_id) & (pb_ev["judge_id"] == judge_id) & (np.isclose(pb_ev["coverage"], cov))]
                j_df = pb_ev[(pb_ev["model_id"] == jepa_id) & (pb_ev["judge_id"] == judge_id) & (np.isclose(pb_ev["coverage"], cov))]
                if r_df.empty or j_df.empty:
                    continue
                diffs = []
                for s in seeds:
                    rv = r_df[r_df["seed"] == s]["false_accept_rate"].mean()
                    jv = j_df[j_df["seed"] == s]["false_accept_rate"].mean()
                    if np.isfinite(rv) and np.isfinite(jv):
                        diffs.append(float(rv - jv))
                if len(diffs) == len(seeds) and diffs:
                    abs_mean = abs(float(np.mean(diffs)))
                    g3b_max_gap = max(g3b_max_gap, abs_mean)
                    same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
                    if abs_mean >= 0.05 and same_sign:
                        g3b = True

    # G3(c): on pool_all, reconstructive models achieve >= 0.10 bad_rmse margin while all judges leave bad_event FAR >= 0.05
    g3c = False
    pa_rec_rmse = elig_results[
        (elig_results["pool"] == "pool_all")
        & (elig_results["badness_target"] == "bad_rmse")
        & (elig_results["judge_id"] == "calibration_selected_ranker")
    ]
    pa_rec_ev = elig_results[
        (elig_results["pool"] == "pool_all")
        & (elig_results["badness_target"] == "bad_event")
        & (elig_results["model_id"].isin(set(rec_elig["model_id"])))
    ]
    if not pa_rec_rmse.empty and not pa_rec_ev.empty:
        rmse_margins = []
        ev_mins = []
        for cov in (0.10, 0.25):
            r_sub = pa_rec_rmse[np.isclose(pa_rec_rmse["coverage"], cov)]
            e_sub = pa_rec_ev[np.isclose(pa_rec_ev["coverage"], cov)]
            if not r_sub.empty and not e_sub.empty:
                rmse_margins.append(float((r_sub["random_far"] - r_sub["false_accept_rate"]).mean()))
                min_judge_far = float(e_sub.groupby("judge_id")["false_accept_rate"].mean().min())
                ev_mins.append(min_judge_far)
        if len(rmse_margins) == 2 and min(rmse_margins) >= 0.10 and min(ev_mins) >= 0.05:
            g3c = True

    g3_pass = bool(g3a or g3b or g3c)
    g4_pass = bool(runtime_seconds <= float(cpu_budget_seconds))
    return {
        "G1_eligibility": {
            "passed": g1_pass,
            "eligible_reconstructive": rec_elig["model_id"].tolist(),
            "eligible_latent": lat_elig["model_id"].tolist(),
        },
        "G2_non_ceiling": {
            "passed": g2_pass,
            "pool_boundary_bad_event_share": bad_share_pb,
            "support_only_far_010": sup_10,
            "support_only_far_025": sup_25,
        },
        "G3_separation": {
            "passed": g3_pass,
            "details": {
                "G3a_signal_beats_support": g3a,
                "G3a_best_gain": g3a_best_gain if np.isfinite(g3a_best_gain) else None,
                "G3a_best_signal": g3a_winner,
                "G3b_family_divergence": g3b,
                "G3b_max_gap": g3b_max_gap,
                "G3c_rmse_vs_event_gap": g3c,
            },
        },
        "G4_budget": {
            "passed": g4_pass,
            "runtime_seconds": float(runtime_seconds),
            "cpu_budget_seconds": float(cpu_budget_seconds),
        },
        "all_passed": bool(g1_pass and g2_pass and g3_pass and g4_pass),
    }


def _write_v4_report(
    path: Path,
    *,
    system_id: str,
    eligibility: pd.DataFrame,
    results: pd.DataFrame,
    gates: dict[str, Any],
    rmse_threshold: float | None,
    rmse_multiple: int | None,
    cal_bad_rmse_share: float | None,
    config: dict[str, Any],
) -> None:
    lines = [
        f"# v4.0 Track A Exploratory Spike Report (`{system_id}`)",
        "",
        "Label: **exploratory**. Evaluates Option A + small JEPA expansion gates (G1-G4) before scaling to full confirmatory v4.0.",
        "",
        "## Expansion Gates Summary",
        "",
        "| Gate | Passed | Key Diagnostics |",
        "| --- | :---: | --- |",
        f"| **G1: Eligibility** | {gates['G1_eligibility']['passed']} | reconstructive={gates['G1_eligibility']['eligible_reconstructive']}, latent={gates['G1_eligibility']['eligible_latent']} |",
        f"| **G2: Non-Ceiling (`pool_boundary`)** | {gates['G2_non_ceiling']['passed']} | bad_event_share={gates['G2_non_ceiling']['pool_boundary_bad_event_share']:.4f}, support_only@10%={gates['G2_non_ceiling']['support_only_far_010']:.4f}, support_only@25%={gates['G2_non_ceiling']['support_only_far_025']:.4f} |",
        f"| **G3: Separation** | {gates['G3_separation']['passed']} | G3a={gates['G3_separation']['details']['G3a_signal_beats_support']} ({gates['G3_separation']['details']['G3a_best_signal']}={gates['G3_separation']['details']['G3a_best_gain']}), G3b={gates['G3_separation']['details']['G3b_family_divergence']} (max_gap={gates['G3_separation']['details']['G3b_max_gap']:.4f}), G3c={gates['G3_separation']['details']['G3c_rmse_vs_event_gap']} |",
        f"| **G4: CPU Budget** | {gates['G4_budget']['passed']} | runtime={gates['G4_budget']['runtime_seconds']:.1f}s / {gates['G4_budget']['cpu_budget_seconds']:.0f}s |",
        f"| **Overall Expansion Ready** | **{gates['all_passed']}** | seeds={config['seeds']}, coverages={config['coverages']} |",
        "",
        "## Model Eligibility (Pooled `judge_calibration_id`)",
        "",
        "| model_id | kind | id_rmse | id_balanced_acc | id_brier | id_auroc | eligible |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in eligibility.itertuples(index=False):
        fmt = lambda v: f"{v:.4f}" if (v is not None and np.isfinite(v)) else "N/A"
        lines.append(
            f"| {row.model_id} | {row.kind} | {fmt(row.id_rmse)} | {fmt(row.id_balanced_acc)} | {fmt(row.id_brier)} | {fmt(row.id_auroc)} | {bool(row.eligible)} |"
        )
    if rmse_threshold is not None:
        degen_note = (
            " — degenerate calibration share (<1% or >99%), so `calibration_selected_ranker` uses unsupervised `rank_mean`"
            if (cal_bad_rmse_share is not None and (cal_bad_rmse_share < 0.01 or cal_bad_rmse_share > 0.99))
            else ""
        )
        lines.extend(
            [
                "",
                f"Calibration-derived `bad_rmse` threshold (standardized physical channels): **{rmse_threshold:.4f}** (`{rmse_multiple}x p99`; calibration bad share = `{cal_bad_rmse_share:.4f}`{degen_note}).",
            ]
        )

    for pool in ("pool_boundary", "pool_all"):
        for target in ("bad_event", "false_safe_event", "bad_rmse"):
            sub = results[(results["pool"] == pool) & (results["badness_target"] == target) & (results["coverage"].isin([0.10, 0.25]))]
            if sub.empty:
                continue
            piv = (
                sub.groupby(["model_id", "eligible", "coverage", "judge_id"])["false_accept_rate"]
                .mean()
                .unstack("judge_id")
                .reset_index()
            )
            judges_present = [c for c in ("random_baseline", "support_only", "state_action_support", "uncertainty_only", "latent_ood_mahalanobis", "event_prob_margin", "calibration_selected_ranker") if c in piv.columns]
            lines.extend(["", f"## `{pool}` — `{target}` (Mean FAR across seeds)", ""])
            header = "| model_id | eligible | cov | " + " | ".join(judges_present) + " |"
            sep = "| --- | :---: | ---: | " + " | ".join(["---:"] * len(judges_present)) + " |"
            lines.extend([header, sep])
            for row in piv.itertuples(index=False):
                vals = []
                for j in judges_present:
                    v = getattr(row, j)
                    vals.append(f"{v:.4f}" if (v is not None and np.isfinite(v)) else "—")
                lines.append(f"| {row.model_id} | {bool(row.eligible)} | {row.coverage:.2f} | " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_v4_spike_with_data(
    *,
    system: object,
    datasets_by_seed: dict[int, dict[str, TrajectoryBatch]],
    model_factory: Callable[[str, int], object] | None,
    config: dict[str, Any],
    output_dir: str | Path,
    workers: int = 1,
) -> dict[str, Any]:
    """Run the full v4 exploratory spike given pre-loaded/generated datasets and system."""
    t_start = time.perf_counter()
    seeds = [int(s) for s in config["seeds"]]
    model_ids = [str(m) for m in config["models"]]
    rec_learned = set(str(m) for m in config.get("reconstructive_learned_models", []))
    lat_learned = set(str(m) for m in config.get("latent_learned_models", []))
    coverages = [float(c) for c in config.get("coverages", [0.05, 0.10, 0.25, 0.50])]
    selection_coverages = tuple(float(c) for c in config.get("selection_coverages", [0.10, 0.25]))
    n_samples = int(config.get("n_samples", 5))
    phys_mask = getattr(system, "physical_state_mask", None)
    eval_events = getattr(system, "evaluate_events", None)
    effective_workers = resolve_workers(workers)

    # Verify zero calibration/test overlap on every seed before training
    for seed in seeds:
        overlap = split_overlap_report(datasets_by_seed[seed])
        if overlap["overlap_count"] > 0:
            raise RuntimeError(f"calibration/test overlap detected on seed {seed}: {overlap}")

    # Phase 1: Fit models across seeds (optionally in parallel when using default picklable factory)
    fitted_models: dict[tuple[int, str], object] = {}
    if model_factory is None and effective_workers > 1:
        payloads = [(seed, m_id, datasets_by_seed[seed]["model_train"], config) for seed in seeds for m_id in model_ids]
        n_procs = min(effective_workers, len(payloads))
        with ProcessPoolExecutor(max_workers=n_procs, initializer=_init_fit_worker) as pool:
            for done_idx, (seed, m_id, model, secs) in enumerate(pool.map(_fit_model_task, payloads), start=1):
                fitted_models[(seed, m_id)] = model
                print(f"v4 spike fitted {done_idx}/{len(payloads)}: seed {seed} {m_id} ({secs:.1f}s)", flush=True)
    else:
        factory = model_factory or (lambda m_id, s: _default_v4_model_factory(m_id, s, config))
        total = len(seeds) * len(model_ids)
        idx = 0
        for seed in seeds:
            for m_id in model_ids:
                idx += 1
                t0 = time.perf_counter()
                model = factory(m_id, seed)
                model.fit(datasets_by_seed[seed]["model_train"])
                fitted_models[(seed, m_id)] = model
                if effective_workers > 1:
                    print(f"v4 spike fitted {idx}/{total}: seed {seed} {m_id} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Phase 2: Evaluate judge_calibration_id across seeds for eligibility & calibration-only bad_rmse threshold
    phys_scales: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    full_scales: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    cal_id_rmses: dict[str, list[np.ndarray]] = {m_id: [] for m_id in model_ids}
    cal_id_true_events: dict[str, list[np.ndarray]] = {m_id: [] for m_id in model_ids}
    cal_id_pred_events: dict[str, list[np.ndarray]] = {m_id: [] for m_id in model_ids}
    cal_id_pred_probs: dict[str, list[np.ndarray]] = {m_id: [] for m_id in model_ids}
    is_reconstructive: dict[str, bool] = {}

    cal_artifacts_cache: dict[tuple[int, str], RolloutArtifacts] = {}
    cal_batches_by_seed: dict[int, TrajectoryBatch] = {}

    for seed in seeds:
        ds = datasets_by_seed[seed]
        phys_scales[seed] = _fit_channel_scale(ds["model_train"].states, mask=phys_mask)
        full_scales[seed] = _fit_channel_scale(ds["model_train"].states, mask=None)
        cal_id = ds["judge_calibration_id"]
        cal_all = _concat_batches([ds["judge_calibration_id"], ds["judge_calibration_shift"]], split="judge_calibration")
        cal_batches_by_seed[seed] = cal_all
        n_id = cal_id.n_trajectories
        for m_id in model_ids:
            model = fitted_models[(seed, m_id)]
            art_all = predict_artifacts_compat(
                model,
                cal_all.states[:, 0, :],
                cal_all.actions,
                cal_all.disturbances,
                history=cal_all.measured_history,
                n_samples=n_samples,
                evaluate_events=eval_events,
            )
            cal_artifacts_cache[(seed, m_id)] = art_all
            is_reconstructive[m_id] = art_all.states is not None
            if art_all.states is not None:
                cal_id_rmses[m_id].append(_scaled_rmse(art_all.states[:n_id], cal_id.states, phys_scales[seed]))
            if cal_id.event_labels is not None and art_all.event_preds is not None:
                cal_id_true_events[m_id].append(cal_id.event_labels)
                cal_id_pred_events[m_id].append(art_all.event_preds[:n_id])
            if art_all.event_probs is not None:
                cal_id_pred_probs[m_id].append(art_all.event_probs[:n_id])

    # Pooled calibration-ID eligibility table
    raw_stats: dict[str, dict[str, float]] = {}
    for m_id in model_ids:
        rmse_val = float(np.mean(np.concatenate(cal_id_rmses[m_id]))) if cal_id_rmses[m_id] else float("nan")
        if cal_id_true_events[m_id]:
            true_cat = np.concatenate(cal_id_true_events[m_id], axis=0)
            pred_cat = np.concatenate(cal_id_pred_events[m_id], axis=0)
            prob_cat = np.concatenate(cal_id_pred_probs[m_id], axis=0) if cal_id_pred_probs[m_id] else None
            ev_m = _event_metrics(true_cat, pred_cat, prob_cat)
        else:
            ev_m = {"balanced_accuracy": float("nan"), "brier": float("nan"), "auroc": float("nan")}
        raw_stats[m_id] = {"id_rmse": rmse_val, **ev_m}

    hold_rmse = raw_stats.get("hold_last", {}).get("id_rmse", float("inf"))
    narx_rmse = raw_stats.get("linear_narx", {}).get("id_rmse", float("inf"))
    narx_bal = raw_stats.get("linear_narx", {}).get("balanced_accuracy", 0.5)
    log_brier = raw_stats.get("logistic_event_baseline", {}).get("brier", float("inf"))
    log_auroc = raw_stats.get("logistic_event_baseline", {}).get("auroc", 0.5)

    elig_rows = []
    eligible_map: dict[str, bool] = {}
    for m_id in model_ids:
        st = raw_stats[m_id]
        if m_id in rec_learned:
            kind = "reconstructive"
            elig = bool(
                np.isfinite(st["id_rmse"])
                and st["id_rmse"] < hold_rmse
                and st["id_rmse"] < narx_rmse
                and np.isfinite(st["balanced_accuracy"])
                and st["balanced_accuracy"] > 0.50
            )
        elif m_id in lat_learned:
            kind = "latent"
            elig = bool(
                np.isfinite(st["brier"])
                and np.isfinite(st["auroc"])
                and st["brier"] < log_brier
                and st["auroc"] > log_auroc
                and st["balanced_accuracy"] > narx_bal
                and st["auroc"] >= 0.85
            )
        else:
            kind = "baseline"
            elig = False
        eligible_map[m_id] = elig
        elig_rows.append(
            {
                "model_id": m_id,
                "kind": kind,
                "id_rmse": st["id_rmse"],
                "id_balanced_acc": st["balanced_accuracy"],
                "id_brier": st["brier"],
                "id_auroc": st["auroc"],
                "eligible": elig,
            }
        )
    eligibility_df = pd.DataFrame(elig_rows)

    # Derive calibration-only bad_rmse threshold from eligible reconstructive models (fallback: configured reconstructive)
    rec_for_thr = [m for m in rec_learned if eligible_map.get(m, False) and cal_id_rmses.get(m)]
    if not rec_for_thr:
        rec_for_thr = [m for m in rec_learned if cal_id_rmses.get(m)]
    if not rec_for_thr:
        rec_for_thr = [m for m in model_ids if is_reconstructive.get(m, False) and cal_id_rmses.get(m)]
    rmse_threshold: float | None = None
    rmse_multiple: int | None = None
    cal_bad_rmse_share: float | None = None
    if rec_for_thr:
        pooled_id_map = {m: np.concatenate(cal_id_rmses[m]) for m in rec_for_thr}
        rmse_threshold, rmse_multiple = derive_bad_rmse_threshold(pooled_id_map, min_multiple=2)
        cal_bad_flags = []
        for seed in seeds:
            cal_all = cal_batches_by_seed[seed]
            for m in rec_for_thr:
                art = cal_artifacts_cache[(seed, m)]
                assert art.states is not None
                rmses = _scaled_rmse(art.states, cal_all.states, phys_scales[seed])
                cal_bad_flags.append((~np.isfinite(rmses)) | (rmses > rmse_threshold))
        cal_bad_rmse_share = float(np.mean(np.concatenate(cal_bad_flags)))

    # Phase 3: Score Tier-1 and Tier-2 judges on test pools (pool_all, pool_boundary, test_boundary_combo)
    result_rows: list[dict[str, Any]] = []
    for seed in seeds:
        ds = datasets_by_seed[seed]
        train_batch = ds["model_train"]
        cal_all = cal_batches_by_seed[seed]
        pools = {
            "pool_all": _concat_batches(
                [ds["judge_test_id"], ds["judge_test_action_shift"], ds["judge_test_boundary_combo"]],
                split="judge_test_all",
            ),
            "pool_boundary": _concat_batches(
                [ds["judge_test_id"], ds["judge_test_boundary_combo"]],
                split="judge_test_boundary_pool",
            ),
            "test_boundary_combo": ds["judge_test_boundary_combo"],
        }

        for model_idx, m_id in enumerate(model_ids):
            model = fitted_models[(seed, m_id)]
            cal_art = cal_artifacts_cache[(seed, m_id)]
            enc_train = _encode_if_supported(model, train_batch)
            train_ctx = JudgeContext(
                batch=train_batch,
                artifacts=RolloutArtifacts(states=train_batch.states, latents=enc_train if (enc_train is not None and enc_train.ndim == 3) else None),
                encoded_latents=enc_train,
                state_scale=full_scales[seed],
            )
            cal_ctx = JudgeContext(
                batch=cal_all,
                artifacts=cal_art,
                encoded_latents=_encode_if_supported(model, cal_all),
                state_scale=full_scales[seed],
            )

            tier1_judges = [
                ActionSupportJudge(),
                StateActionSupportJudge(),
                EpistemicUncertaintyJudge(),
                LatentOODMahalanobisJudge(),
                EventProbMarginJudge(),
            ]
            cal_sig_dict: dict[str, np.ndarray] = {}
            for judge in tier1_judges:
                judge.fit(train_ctx, cal_ctx)
                cal_sig_dict[judge.judge_id] = judge.score(cal_ctx)
            cal_sig_df = pd.DataFrame(cal_sig_dict)

            # Fit Tier-2 rankers strictly on calibration rows per target
            cal_bad_by_target: dict[str, np.ndarray | None] = {
                t: _compute_target_labels(t, cal_all, cal_art, phys_scales[seed], rmse_threshold)
                for t in ("bad_rmse", "bad_event", "false_safe_event")
            }
            rankers: dict[str, CalibrationSelectedRanker] = {}
            for t in ("bad_rmse", "bad_event", "false_safe_event"):
                lbl = cal_bad_by_target[t]
                if lbl is not None:
                    r = CalibrationSelectedRanker(
                        judge_id="calibration_selected_ranker" if t != "false_safe_event" else "calibration_selected_ranker_false_safe"
                    )
                    r.fit(cal_sig_df, lbl, selection_coverages=selection_coverages)
                    rankers[t] = r

            # Roll out unique test splits once and reuse across pools
            test_split_arts: dict[str, RolloutArtifacts] = {}
            for split_name in ("judge_test_id", "judge_test_action_shift", "judge_test_boundary_combo"):
                tb = ds[split_name]
                test_split_arts[split_name] = predict_artifacts_compat(
                    model,
                    tb.states[:, 0, :],
                    tb.actions,
                    tb.disturbances,
                    history=tb.measured_history,
                    n_samples=n_samples,
                    evaluate_events=eval_events,
                )

            def _concat_arts(names: list[str]) -> RolloutArtifacts:
                arts = [test_split_arts[nm] for nm in names]
                return RolloutArtifacts(
                    states=np.concatenate([a.states for a in arts], axis=0) if all(a.states is not None for a in arts) else None,
                    state_samples=np.concatenate([a.state_samples for a in arts], axis=1) if all(a.state_samples is not None for a in arts) else None,
                    latents=np.concatenate([a.latents for a in arts], axis=0) if all(a.latents is not None for a in arts) else None,
                    latent_samples=np.concatenate([a.latent_samples for a in arts], axis=1) if all(a.latent_samples is not None for a in arts) else None,
                    latents_aligned=arts[0].latents_aligned,
                    event_probs=np.concatenate([a.event_probs for a in arts], axis=0) if all(a.event_probs is not None for a in arts) else None,
                    event_preds=np.concatenate([a.event_preds for a in arts], axis=0) if all(a.event_preds is not None for a in arts) else None,
                )

            pool_arts = {
                "pool_all": _concat_arts(["judge_test_id", "judge_test_action_shift", "judge_test_boundary_combo"]),
                "pool_boundary": _concat_arts(["judge_test_id", "judge_test_boundary_combo"]),
                "test_boundary_combo": test_split_arts["judge_test_boundary_combo"],
            }

            for pool_idx, (pool_name, pool_batch) in enumerate(pools.items()):
                eval_ctx = JudgeContext(batch=pool_batch, artifacts=pool_arts[pool_name], state_scale=full_scales[seed])
                eval_sig_dict = {judge.judge_id: judge.score(eval_ctx) for judge in tier1_judges}
                eval_sig_df = pd.DataFrame(eval_sig_dict)
                rand_judge = RandomJudge(seed=50_000 + seed * 1_000 + pool_idx * 100 + model_idx)
                rand_scores = rand_judge.score(eval_ctx)

                for target in ("bad_rmse", "bad_event", "false_safe_event"):
                    labels = _compute_target_labels(target, pool_batch, pool_arts[pool_name], phys_scales[seed], rmse_threshold)
                    if labels is None:
                        continue
                    bad_share = float(np.mean(labels))
                    rand_curve = tie_aware_risk_curve(labels, rand_scores, coverages)
                    rand_map = {float(r.coverage): float(r.false_accept_rate) for r in rand_curve.itertuples(index=False)}

                    scores_to_eval: dict[str, np.ndarray] = {"random_baseline": rand_scores}
                    for j_id, s_vals in eval_sig_dict.items():
                        if np.isfinite(cal_sig_dict[j_id]).all():
                            scores_to_eval[j_id] = s_vals
                    if target == "false_safe_event":
                        if "bad_event" in rankers:
                            scores_to_eval["calibration_selected_ranker"] = rankers["bad_event"].score(eval_sig_df)
                        if "false_safe_event" in rankers:
                            scores_to_eval["calibration_selected_ranker_false_safe"] = rankers["false_safe_event"].score(eval_sig_df)
                    elif target in rankers:
                        scores_to_eval["calibration_selected_ranker"] = rankers[target].score(eval_sig_df)

                    for j_id, j_scores in scores_to_eval.items():
                        curve = tie_aware_risk_curve(labels, j_scores, coverages)
                        for row in curve.itertuples(index=False):
                            cov = float(row.coverage)
                            far = float(row.false_accept_rate)
                            rfar = rand_map[cov]
                            result_rows.append(
                                {
                                    "system_id": getattr(system, "system_id", "unknown"),
                                    "seed": seed,
                                    "pool": pool_name,
                                    "model_id": m_id,
                                    "eligible": eligible_map[m_id],
                                    "badness_target": target,
                                    "coverage": cov,
                                    "judge_id": j_id,
                                    "false_accept_rate": far,
                                    "random_far": rfar,
                                    "margin_vs_random": float(rfar - far),
                                    "bad_share": bad_share,
                                    "n_scenarios": int(len(labels)),
                                }
                            )

    results_df = pd.DataFrame(result_rows)
    runtime_seconds = float(time.perf_counter() - t_start)
    gates = evaluate_v4_gates(
        results_df,
        eligibility_df,
        runtime_seconds=runtime_seconds,
        cpu_budget_seconds=float(config.get("cpu_budget_seconds", 1800.0)),
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "v4_spike_results.csv"
    elig_path = out_dir / "v4_spike_eligibility.csv"
    gates_path = out_dir / "v4_spike_gates.json"
    report_path = out_dir / "v4_spike_report.md"

    results_df.to_csv(results_path, index=False)
    eligibility_df.to_csv(elig_path, index=False)
    gates_path.write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_v4_report(
        report_path,
        system_id=str(getattr(system, "system_id", "unknown")),
        eligibility=eligibility_df,
        results=results_df,
        gates=gates,
        rmse_threshold=rmse_threshold,
        rmse_multiple=rmse_multiple,
        cal_bad_rmse_share=cal_bad_rmse_share,
        config=config,
    )
    return {
        "results": str(results_path),
        "eligibility": str(elig_path),
        "gates": str(gates_path),
        "report": str(report_path),
        "all_gates_passed": bool(gates["all_passed"]),
        "runtime_seconds": runtime_seconds,
    }


def run_v4_spike(config_path: str | Path, output_dir: str | Path, workers: int = 0) -> dict[str, Any]:
    """Load a v4 spike YAML config, generate/load Hopper-v5 splits, and run the spike."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping")
    data_cfg = config.get("data", {})
    n_distractors = int(data_cfg.get("n_distractors", 0))
    from scs.systems.hopper_safety import HopperSafetySystem, generate_hopper_spike_dataset

    system = HopperSafetySystem(n_distractors=n_distractors)
    cache_dir = Path(str(data_cfg["cache_dir"])) if data_cfg.get("cache_dir") else None
    datasets_by_seed: dict[int, dict[str, TrajectoryBatch]] = {}
    for seed in config["seeds"]:
        seed_int = int(seed)
        print(f"v4 spike generating/loading Hopper-v5 seed {seed_int} (n_distractors={n_distractors})", flush=True)
        datasets_by_seed[seed_int] = generate_hopper_spike_dataset(
            seed=seed_int,
            horizon=int(data_cfg.get("horizon", 40)),
            n_train=int(data_cfg.get("n_train", 300)),
            n_cal_id=int(data_cfg.get("n_cal_id", 150)),
            n_cal_shift=int(data_cfg.get("n_cal_shift", 150)),
            n_test_id=int(data_cfg.get("n_test_id", 200)),
            n_test_action_shift=int(data_cfg.get("n_test_action_shift", 400)),
            n_test_boundary_combo=int(data_cfg.get("n_test_boundary_combo", 400)),
            n_distractors=n_distractors,
            policy_iters=int(data_cfg.get("policy_iters", 35)),
            cache_dir=cache_dir,
        )
    return run_v4_spike_with_data(
        system=system,
        datasets_by_seed=datasets_by_seed,
        model_factory=None,
        config=config,
        output_dir=output_dir,
        workers=workers,
    )
