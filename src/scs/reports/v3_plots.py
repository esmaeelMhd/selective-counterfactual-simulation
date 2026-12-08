"""Publication-grade figure builders for frozen v3 Stage B confirmatory results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scs.experiments.v3 import bootstrap_interval, interval_table, load_v3_config


def _q3_guard_summary(results: pd.DataFrame, config: dict[str, Any]) -> dict[str, dict[str, float | bool]]:
    primary = results[(results["coverage_role"] == "primary") & (results["eligible"] == True)]
    guard_id = str(config.get("event_guard_on_bsm1", "event_guard_no_invariant"))
    guard = primary[(primary["judge_id"] == guard_id) & (primary["badness_target"] == "bad_event")].copy()
    guard["margin_vs_primary"] = guard["primary_far"] - guard["false_accept_rate"]
    guard["margin_vs_simple"] = guard["calibration_simple_far"] - guard["false_accept_rate"]
    n_samples = int(config.get("bootstrap_samples", 500))
    seed_val = int(config.get("bootstrap_seed", 2025))
    rng = np.random.default_rng(seed_val + 17)
    out: dict[str, dict[str, float | bool]] = {}
    for cov, group in guard.groupby("coverage", sort=True):
        by_seed = group.groupby("seed", as_index=False).agg(
            margin_vs_primary=("margin_vs_primary", "mean"),
            margin_vs_simple=("margin_vs_simple", "mean"),
        )
        ci_low_p, ci_high_p = bootstrap_interval(by_seed["margin_vs_primary"].to_numpy(dtype=float), rng, n_samples)
        ci_low_s, ci_high_s = bootstrap_interval(by_seed["margin_vs_simple"].to_numpy(dtype=float), rng, n_samples)
        primary_far = float(group["primary_far"].mean())
        simple_far = float(group["calibration_simple_far"].mean())
        out[f"{float(cov):.2f}"] = {
            "guard_far": float(group["false_accept_rate"].mean()),
            "primary_far": primary_far,
            "simple_far": simple_far,
            "margin_vs_primary": float(group["margin_vs_primary"].mean()),
            "ci_low_vs_primary": float(ci_low_p),
            "ci_high_vs_primary": float(ci_high_p),
            "margin_vs_simple": float(group["margin_vs_simple"].mean()),
            "ci_low_vs_simple": float(ci_low_s),
            "ci_high_vs_simple": float(ci_high_s),
            "room_for_q3": bool(primary_far >= 0.05 and simple_far >= 0.05),
        }
    return out


def build_stage_b_hero_figure(
    results_csv: str | Path = "results/v3/stage_b/stage_b_results.csv",
    config_path: str | Path = "configs/v3/stage_b.yaml",
    output_png: str | Path = "docs/v3/figures/stage_b_hero.png",
    manifest_path: str | Path | None = "docs/v3/figures/stage_b_hero_manifest.json",
) -> dict[str, Any]:
    """Render the 3-panel v3 Stage B BSM1 hero figure and optional verified JSON manifest."""
    results = pd.read_csv(Path(results_csv))
    config = load_v3_config(Path(config_path))
    intervals = interval_table(results, config)
    q3_map = _q3_guard_summary(results, config)

    git_commit = str(results["git_commit"].iloc[0])
    git_dirty = bool(results["git_dirty"].iloc[0])
    protocol_sha256 = str(results["protocol_sha256"].iloc[0])

    elig = results[results["eligible"] == True].copy()
    coverages = [0.05, 0.10, 0.25, 0.50, 0.75]
    x_pos = np.arange(len(coverages), dtype=float)
    x_labels = ["5%", "10%", "25%", "50%", "75%"]

    q1_map: dict[str, dict[str, float]] = {}
    q2_map: dict[str, dict[str, float]] = {}
    for row in intervals.itertuples(index=False):
        key = f"{float(row.coverage):.2f}"
        entry = {
            "bad_share": float(row.bad_share),
            "mean_margin": float(row.mean_margin),
            "mean_relative_margin": float(row.mean_relative_margin),
            "bootstrap_low": float(row.bootstrap_low),
            "bootstrap_high": float(row.bootstrap_high),
            "interval_width": float(row.interval_width),
        }
        if row.badness_target == "bad_rmse":
            q1_map[key] = entry
        elif row.badness_target == "bad_event":
            q2_map[key] = entry

    ens_ev_05 = elig[
        (elig["model_id"] == "ensemble_lstm")
        & (elig["badness_target"] == "bad_event")
        & (np.isclose(elig["coverage"], 0.05))
    ]
    sup_ev_05_ens = float(ens_ev_05[ens_ev_05["judge_id"] == "support_only"]["false_accept_rate"].mean())
    unc_ev_05_ens = float(ens_ev_05[ens_ev_05["judge_id"] == "uncertainty_only"]["false_accept_rate"].mean())

    # Styling
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.3,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), gridspec_kw={"width_ratios": [1.05, 1.05, 1.18]})
    fig.patch.set_facecolor("white")

    series_spec = [
        ("random_baseline", "Random baseline", "#4D4D4D", "--", "o", 1.8),
        ("calibration_selected_candidate_ranker", "Calibrated ranker (primary)", "#1B4F72", "-", "s", 2.4),
        ("support_only", "Action/input support", "#D95F02", "-", "^", 2.0),
        ("uncertainty_only", "Ensemble uncertainty*", "#1B9E77", "-", "D", 2.0),
        ("event_guard_no_invariant", "Event guard (Q3)*", "#7570B3", ":", "v", 2.0),
    ]

    for ax, target, title, ymax in (
        (axes[0], "bad_rmse", "(a) Trajectory Error (bad_rmse) — Q1: YES", 0.94),
        (axes[1], "bad_event", "(b) Effluent Limit Events (bad_event) — Q2/Q3: NO", 0.56),
    ):
        ax.set_facecolor("#FAFAFA")
        ax.axvspan(-0.35, 1.35, color="#EAF2F8", alpha=0.85, zorder=0)
        ax.axvline(1.35, color="#95A5A6", linestyle=":", linewidth=1.0, zorder=1)
        ax.text(0.5, ymax * 0.97, "Primary (5–10%)", ha="center", va="top", fontsize=7.8, color="#2C3E50", fontweight="bold")
        ax.text(2.9, ymax * 0.97, "Descriptive (25–75%)", ha="center", va="top", fontsize=7.8, color="#566573")

        sub_t = elig[elig["badness_target"] == target]
        for j_id, label, color, ls, marker, lw in series_spec:
            sub_j = sub_t[sub_t["judge_id"] == j_id]
            if sub_j.empty:
                continue
            ys = [float(sub_j[np.isclose(sub_j["coverage"], c)]["false_accept_rate"].mean()) for c in coverages]
            ax.plot(
                x_pos,
                ys,
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=lw,
                markersize=5.4,
                zorder=3,
            )

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Coverage (accepted share)")
        ax.set_ylabel("False-Accept Rate (FAR, lower is better)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlim(-0.35, 4.35)
        ax.set_ylim(-0.02, ymax)
        ax.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Data-driven annotations on Panels (a) and (b)
    rmse_05 = elig[(elig["badness_target"] == "bad_rmse") & np.isclose(elig["coverage"], 0.05)]
    prim_rmse_05 = float(
        rmse_05[rmse_05["judge_id"] == "calibration_selected_candidate_ranker"]["false_accept_rate"].mean()
    )
    ev_05 = elig[(elig["badness_target"] == "bad_event") & np.isclose(elig["coverage"], 0.05)]
    sup_ev_05_all = float(ev_05[ev_05["judge_id"] == "support_only"]["false_accept_rate"].mean())
    rand_ev_05_all = float(ev_05[ev_05["judge_id"] == "random_baseline"]["false_accept_rate"].mean())
    ev_25 = elig[(elig["badness_target"] == "bad_event") & np.isclose(elig["coverage"], 0.25)]
    prim_ev_25_all = float(
        ev_25[ev_25["judge_id"] == "calibration_selected_candidate_ranker"]["false_accept_rate"].mean()
    )
    q1_rel_label = f"-{100.0 * q1_map['0.05']['mean_relative_margin']:.1f}% FAR\nat 5% cov"
    support_backfire_label = f"support_only backfires\n({sup_ev_05_all:.3f} vs {rand_ev_05_all:.3f} random)"

    axes[0].annotate(
        q1_rel_label,
        xy=(0.0, prim_rmse_05),
        xytext=(0.75, 0.24),
        fontsize=8.2,
        fontweight="bold",
        color="#1B4F72",
        arrowprops={"arrowstyle": "->", "color": "#1B4F72", "lw": 1.1},
    )
    axes[1].annotate(
        support_backfire_label,
        xy=(0.0, sup_ev_05_all),
        xytext=(1.55, 0.435),
        fontsize=8.0,
        fontweight="bold",
        color="#B84A00",
        arrowprops={"arrowstyle": "->", "color": "#D95F02", "lw": 1.1},
    )
    axes[1].annotate(
        "All judges >= random\nat 25% coverage",
        xy=(2.0, prim_ev_25_all),
        xytext=(2.05, 0.095),
        fontsize=8.0,
        color="#34495E",
        arrowprops={"arrowstyle": "->", "color": "#566573", "lw": 1.0},
    )

    # Panel (c): Forest plot of confirmatory Q1, Q2, Q3 margins with 95% bootstrap CIs
    ax_c = axes[2]
    ax_c.set_facecolor("#FAFAFA")

    def _pass_primary(entry: dict[str, float]) -> bool:
        return (
            entry["mean_margin"] >= 0.05
            and entry["mean_relative_margin"] >= 0.10
            and entry["bootstrap_low"] > 0.0
        )

    def _pass_q3(entry: dict[str, float | bool]) -> bool:
        return (
            bool(entry["room_for_q3"])
            and float(entry["margin_vs_primary"]) >= 0.05
            and float(entry["ci_low_vs_primary"]) > 0.0
            and float(entry["margin_vs_simple"]) >= 0.05
            and float(entry["ci_low_vs_simple"]) > 0.0
        )

    forest_items = [
        ("Q1: bad_rmse @ 5%", q1_map["0.05"]["mean_margin"], q1_map["0.05"]["bootstrap_low"], q1_map["0.05"]["bootstrap_high"], _pass_primary(q1_map["0.05"])),
        ("Q1: bad_rmse @ 10%", q1_map["0.10"]["mean_margin"], q1_map["0.10"]["bootstrap_low"], q1_map["0.10"]["bootstrap_high"], _pass_primary(q1_map["0.10"])),
        ("Q2: bad_event @ 5%", q2_map["0.05"]["mean_margin"], q2_map["0.05"]["bootstrap_low"], q2_map["0.05"]["bootstrap_high"], _pass_primary(q2_map["0.05"])),
        ("Q2: bad_event @ 10%", q2_map["0.10"]["mean_margin"], q2_map["0.10"]["bootstrap_low"], q2_map["0.10"]["bootstrap_high"], _pass_primary(q2_map["0.10"])),
        ("Q3: guard vs prim @ 5%", q3_map["0.05"]["margin_vs_primary"], q3_map["0.05"]["ci_low_vs_primary"], q3_map["0.05"]["ci_high_vs_primary"], _pass_q3(q3_map["0.05"])),
        ("Q3: guard vs prim @ 10%", q3_map["0.10"]["margin_vs_primary"], q3_map["0.10"]["ci_low_vs_primary"], q3_map["0.10"]["ci_high_vs_primary"], _pass_q3(q3_map["0.10"])),
    ]
    y_pos = np.arange(len(forest_items))[::-1]
    ax_c.axvline(0.0, color="#4D4D4D", linewidth=1.1, zorder=1)
    ax_c.axvline(0.05, color="#7F8C8D", linestyle="--", linewidth=1.0, zorder=1)
    ax_c.text(0.06, 5.42, "+0.05 cut", fontsize=7.6, color="#566573", va="top")

    for y, (lbl, mean, lo, hi, passed) in zip(y_pos, forest_items, strict=True):
        color = "#1E8449" if passed else "#C0392B"
        ax_c.errorbar(
            mean,
            y,
            xerr=[[max(0.0, mean - lo)], [max(0.0, hi - mean)]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=3.5,
            markersize=6.0,
            zorder=3,
        )
        verdict = "PASS" if passed else "FAIL"
        x_txt = hi + 0.025 if mean < 0.5 else lo - 0.03
        ha_txt = "left" if mean < 0.5 else "right"
        ax_c.text(x_txt, y, f"{mean:+.3f} ({verdict})", va="center", ha=ha_txt, fontsize=8.0, fontweight="bold", color=color)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([item[0] for item in forest_items])
    ax_c.set_xlim(-0.16, 0.88)
    ax_c.set_ylim(-0.6, 5.65)
    ax_c.set_xlabel("FAR Reduction Margin (95% seed bootstrap CI)")
    ax_c.set_title("(c) Confirmatory Q1–Q3 Decision Margins", fontweight="bold", pad=10)
    ax_c.grid(axis="x", color="#DCE1E5", linewidth=0.7, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.995),
        ncol=5,
        frameon=False,
        columnspacing=1.2,
    )
    fig.text(
        0.5,
        0.008,
        f"Pre-registered confirmatory Stage B on BSM1 (10 seeds, 2,000 test scenarios/seed; *ensemble_lstm only)  |  commit {git_commit[:7]}  |  protocol_sha256 {protocol_sha256[:12]}",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#566573",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.92))

    out_png = Path(output_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    summary = {
        "results_csv": str(results_csv),
        "config_path": str(config_path),
        "output_png": str(out_png),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "protocol_sha256": protocol_sha256,
        "q1_bad_rmse": q1_map,
        "q2_bad_event": q2_map,
        "q3_event_guard": q3_map,
        "diagnostics": {
            "support_only_bad_event_far_005_ensemble": sup_ev_05_ens,
            "uncertainty_only_bad_event_far_005_ensemble": unc_ev_05_ens,
        },
        "annotations": {
            "q1_rel_far_005_label": q1_rel_label,
            "support_backfire_label": support_backfire_label,
        },
    }
    if manifest_path is not None:
        m_path = Path(manifest_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def build_event_aware_figure(
    event_aware_csv: str | Path = "results/v3/stage_b_event_aware/event_aware_results.csv",
    conformal_csv: str | Path = "results/v3/stage_b_event_aware/conformal_split_abstention.csv",
    stage_b_csv: str | Path = "results/v3/stage_b/stage_b_results.csv",
    output_png: str | Path = "docs/v3/figures/stage_b_event_aware.png",
) -> dict[str, Any]:
    """Render 3-panel post-freeze diagnostic comparing target-aligned event refusal against Stage B."""
    ea = pd.read_csv(Path(event_aware_csv))
    conf = pd.read_csv(Path(conformal_csv))
    sb = pd.read_csv(Path(stage_b_csv))
    sb_ev = sb[(sb["eligible"] == True) & (sb["badness_target"] == "bad_event")].copy()
    combined = pd.concat(
        [
            sb_ev[["seed", "model_id", "coverage", "judge_id", "false_accept_rate"]],
            ea[["seed", "model_id", "coverage", "judge_id", "false_accept_rate"]],
        ],
        ignore_index=True,
    )

    coverages = [0.05, 0.10, 0.25, 0.50, 0.75]
    x_pos = np.arange(len(coverages), dtype=float)
    x_labels = ["5%", "10%", "25%", "50%", "75%"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.0,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.75), gridspec_kw={"width_ratios": [1.12, 1.0, 1.08]})
    fig.patch.set_facecolor("white")

    # Panel (a): ensemble_lstm bad_event risk-coverage (frozen global vs. target-aligned)
    ax_a = axes[0]
    ax_a.set_facecolor("#FAFAFA")
    ax_a.axvspan(-0.35, 1.35, color="#EAF2F8", alpha=0.85, zorder=0)
    ax_a.axvline(1.35, color="#95A5A6", linestyle=":", linewidth=1.0, zorder=1)
    ens = combined[combined["model_id"] == "ensemble_lstm"]
    panel_a_series = [
        ("random_baseline", "Random baseline", "#4D4D4D", "--", "o", 1.7),
        ("calibration_selected_candidate_ranker", "Stage B calibrated ranker", "#7F8C8D", ":", "s", 1.8),
        ("uncertainty_only", "Global uncertainty (136-state)", "#D95F02", "--", "^", 1.9),
        ("event_margin_only", "Effluent boundary margin", "#B9770E", "-.", "P", 1.9),
        ("event_vote_entropy", "Ensemble event-vote entropy", "#7570B3", ":", "v", 1.9),
        ("effluent_uncertainty_only", "Effluent-only uncertainty", "#1B9E77", "-", "D", 2.1),
        ("conformal_event_margin", "Conformal event margin", "#145A32", "-", "o", 2.5),
    ]
    for j_id, label, color, ls, marker, lw in panel_a_series:
        sub = ens[ens["judge_id"] == j_id]
        ys = [float(sub[np.isclose(sub["coverage"], c)]["false_accept_rate"].mean()) for c in coverages]
        ax_a.plot(x_pos, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.0, zorder=3)
    conf_005 = float(
        ens[(ens["judge_id"] == "conformal_event_margin") & (np.isclose(ens["coverage"], 0.05))]["false_accept_rate"].mean()
    )
    conf_010 = float(
        ens[(ens["judge_id"] == "conformal_event_margin") & (np.isclose(ens["coverage"], 0.10))]["false_accept_rate"].mean()
    )
    conf_025 = float(
        ens[(ens["judge_id"] == "conformal_event_margin") & (np.isclose(ens["coverage"], 0.25))]["false_accept_rate"].mean()
    )
    ea_annotation_label = f"{conf_005:.3f} @ 5%, {conf_010:.3f} @ 10%, {conf_025:.3f} @ 25%"
    ax_a.annotate(
        ea_annotation_label,
        xy=(1.0, conf_010),
        xytext=(1.55, 0.018),
        fontsize=7.6,
        fontweight="bold",
        color="#145A32",
        arrowprops={"arrowstyle": "->", "color": "#145A32", "lw": 1.1},
    )
    ax_a.set_title("(a) Target-Aligned Refusal (ensemble_lstm)", fontweight="bold", pad=10)
    ax_a.set_xlabel("Coverage (accepted share)")
    ax_a.set_ylabel("Event False-Accept Rate (FAR)")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(x_labels)
    ax_a.set_xlim(-0.35, 4.35)
    ax_a.set_ylim(-0.015, 0.43)
    ax_a.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(
        loc="upper left",
        ncol=2,
        columnspacing=0.9,
        handlelength=1.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#DCE1E5",
        fontsize=7.0,
    )

    # Panel (b): Deterministic lstm_world vs. ensemble_lstm (why epistemic scaling is required)
    ax_b = axes[1]
    ax_b.set_facecolor("#FAFAFA")
    ax_b.axvspan(-0.35, 1.35, color="#EAF2F8", alpha=0.85, zorder=0)
    ax_b.axvline(1.35, color="#95A5A6", linestyle=":", linewidth=1.0, zorder=1)
    lstm = combined[combined["model_id"] == "lstm_world"]
    panel_b_series = [
        (lstm, "random_baseline", "Random (lstm_world)", "#4D4D4D", "--", "o", 1.6),
        (lstm, "event_margin_only", "Margin only (deterministic LSTM)", "#C0392B", "-", "^", 2.1),
        (lstm, "conformal_event_margin", "Unstudentized conformal (LSTM)", "#E67E22", ":", "s", 2.0),
        (ens, "event_margin_only", "Margin only (ensemble mean)", "#B9770E", "-.", "P", 1.9),
        (ens, "conformal_event_margin", "Studentized conformal (ensemble)", "#145A32", "-", "o", 2.5),
    ]
    for frame, j_id, label, color, ls, marker, lw in panel_b_series:
        sub = frame[frame["judge_id"] == j_id]
        ys = [float(sub[np.isclose(sub["coverage"], c)]["false_accept_rate"].mean()) for c in coverages]
        ax_b.plot(x_pos, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.0, zorder=3)
    ax_b.set_title("(b) Margin Alone Needs Epistemic Scaling", fontweight="bold", pad=10)
    ax_b.set_xlabel("Coverage (accepted share)")
    ax_b.set_ylabel("Event False-Accept Rate (FAR)")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(x_labels)
    ax_b.set_xlim(-0.35, 4.35)
    ax_b.set_ylim(-0.015, 0.43)
    ax_b.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DCE1E5", fontsize=7.2)

    # Panel (c): Simultaneous 90% split-conformal marginal risk P(bad & accept) vs. conditional FAR
    ax_c = axes[2]
    ax_c.set_facecolor("#FAFAFA")
    splits = [
        ("judge_test_dry_holdout", "Dry\nholdout"),
        ("judge_test_dry_control", "Dry\ncontrol"),
        ("judge_test_rain", "Rain\nnominal"),
        ("judge_test_rain_control", "Rain +\ncontrol"),
    ]
    bar_x = np.arange(len(splits), dtype=float)
    width = 0.36
    ens_margs, ens_fars, ens_covs = [], [], []
    lstm_margs, lstm_fars, lstm_covs = [], [], []
    for sp, _ in splits:
        e_sub = conf[(conf["model_id"] == "ensemble_lstm") & (conf["split"] == sp)]
        l_sub = conf[(conf["model_id"] == "lstm_world") & (conf["split"] == sp)]
        e_marg = (
            e_sub["marginal_false_accept_rate"].astype(float)
            if "marginal_false_accept_rate" in e_sub.columns
            else e_sub["coverage"].astype(float) * e_sub["false_accept_rate"].fillna(0.0).astype(float)
        )
        l_marg = (
            l_sub["marginal_false_accept_rate"].astype(float)
            if "marginal_false_accept_rate" in l_sub.columns
            else l_sub["coverage"].astype(float) * l_sub["false_accept_rate"].fillna(0.0).astype(float)
        )
        ens_margs.append(float(e_marg.mean()))
        ens_fars.append(float(e_sub["false_accept_rate"].dropna().mean()))
        ens_covs.append(float(e_sub["coverage"].mean()))
        lstm_margs.append(float(l_marg.mean()))
        lstm_fars.append(float(l_sub["false_accept_rate"].dropna().mean()))
        lstm_covs.append(float(l_sub["coverage"].mean()))

    bars_e = ax_c.bar(
        bar_x - width / 2,
        ens_margs,
        width,
        label="ensemble_lstm marginal P(bad & acc)",
        color="#1B9E77",
        zorder=3,
    )
    bars_l = ax_c.bar(
        bar_x + width / 2,
        lstm_margs,
        width,
        label="lstm_world marginal P(bad & acc)",
        color="#C0392B",
        alpha=0.85,
        zorder=3,
    )
    ax_c.scatter(
        bar_x - width / 2,
        ens_fars,
        marker="D",
        s=30,
        facecolors="white",
        edgecolors="#145A32",
        linewidths=1.4,
        zorder=5,
        label="Conditional FAR P(bad | acc)",
    )
    ax_c.scatter(
        bar_x + width / 2,
        lstm_fars,
        marker="D",
        s=30,
        facecolors="white",
        edgecolors="#922B21",
        linewidths=1.4,
        zorder=5,
    )
    ax_c.axhline(
        0.10,
        color="#2C3E50",
        linestyle="--",
        linewidth=1.2,
        zorder=4,
        label="Nominal marginal bound (alpha = 0.10)",
    )
    ymax_c = max(0.54, max(ens_fars + lstm_fars + ens_margs + lstm_margs) + 0.13)
    for bar, far, cov in zip(bars_e, ens_fars, ens_covs, strict=True):
        top = max(bar.get_height(), far if np.isfinite(far) else 0.0)
        label_y = top + 0.015
        if 0.068 <= label_y <= 0.106:
            label_y = 0.110
        ax_c.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{cov:.0%}\ncov",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#145A32",
        )
    for bar, far, cov in zip(bars_l, lstm_fars, lstm_covs, strict=True):
        top = max(bar.get_height(), far if np.isfinite(far) else 0.0)
        label_y = top + 0.015
        if 0.068 <= label_y <= 0.106:
            label_y = 0.110
        ax_c.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{cov:.0%}\ncov",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#922B21",
        )

    ax_c.set_title("(c) Simultaneous 90% Conformal Abstention", fontweight="bold", pad=10)
    ax_c.set_xticks(bar_x)
    ax_c.set_xticklabels([lbl for _, lbl in splits])
    ax_c.set_ylabel("Marginal Risk (bars) & Conditional FAR (diamonds)")
    ax_c.set_ylim(0.0, ymax_c)
    ax_c.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#DCE1E5", fontsize=6.6)

    fig.text(
        0.5,
        0.008,
        "Post-freeze exploratory diagnostic on the same 10 Stage B BSM1 seeds (2,000 test scenarios/seed; simultaneous Bonferroni alpha/5 calibrated on dry weather only)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#566573",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.99))

    out_png = Path(output_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return {
        "output_png": str(out_png),
        "annotation_label": ea_annotation_label,
        "ensemble_conformal_far_005": conf_005,
        "ensemble_conformal_far_010": conf_010,
        "ensemble_conformal_far_025": conf_025,
        "ensemble_marginal_risk_rain_control": ens_margs[-1],
        "lstm_marginal_risk_rain_control": lstm_margs[-1],
        "ensemble_cond_far_rain_control": ens_fars[-1],
        "lstm_cond_far_rain_control": lstm_fars[-1],
    }


def build_followup_figure(
    ranking_csv: str | Path = "results/v3/stage_b_followup/ranking_results.csv",
    selective_csv: str | Path = "results/v3/stage_b_followup/selective_risk_results.csv",
    output_png: str | Path = "docs/v3/figures/stage_b_followup.png",
) -> dict[str, Any]:
    """Render 3-panel Option 3 figure: multi-family ranking + shift-aware selective risk control."""
    rank_df = pd.read_csv(Path(ranking_csv))
    sel_df = pd.read_csv(Path(selective_csv))
    ev_df = rank_df[rank_df["badness_target"] == "bad_event"].copy()

    coverages = [0.05, 0.10, 0.25, 0.50, 0.75]
    x_pos = np.arange(len(coverages), dtype=float)
    x_labels = ["5%", "10%", "25%", "50%", "75%"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.1,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.6,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), gridspec_kw={"width_ratios": [1.05, 1.12, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel (a): Multi-family bad_event FAR curves (LSTM vs. Markovian ResMLP)
    ax_a = axes[0]
    ax_a.set_facecolor("#FAFAFA")
    ax_a.axvspan(-0.35, 1.35, color="#EAF2F8", alpha=0.85, zorder=0)
    ax_a.axvline(1.35, color="#95A5A6", linestyle=":", linewidth=1.0, zorder=1)
    panel_a_spec = [
        ("ensemble_lstm", "random_baseline", "Random (LSTM ens.)", "#4D4D4D", "--", "o", 1.5),
        ("ensemble_res_mlp", "random_baseline", "Random (ResMLP ens.)", "#7F8C8D", ":", "o", 1.5),
        ("ensemble_res_mlp", "event_margin_only", "Margin only (ResMLP ens.)", "#C0392B", "-.", "^", 1.9),
        ("ensemble_lstm", "event_margin_only", "Margin only (LSTM ens.)", "#E67E22", "-.", "P", 1.8),
        ("ensemble_res_mlp", "studentized_event_margin", "Studentized margin (ResMLP)", "#2471A3", "-", "s", 2.3),
        ("ensemble_lstm", "studentized_event_margin", "Studentized margin (LSTM)", "#145A32", "-", "D", 2.4),
    ]
    for model_id, judge_id, label, color, ls, marker, lw in panel_a_spec:
        sub = ev_df[(ev_df["model_id"] == model_id) & (ev_df["judge_id"] == judge_id)]
        ys = [float(sub[np.isclose(sub["coverage"], c)]["false_accept_rate"].mean()) for c in coverages]
        ax_a.plot(x_pos, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=4.8, zorder=3)

    res_005 = float(
        ev_df[
            (ev_df["model_id"] == "ensemble_res_mlp")
            & (ev_df["judge_id"] == "studentized_event_margin")
            & np.isclose(ev_df["coverage"], 0.05)
        ]["false_accept_rate"].mean()
    )
    lstm_005 = float(
        ev_df[
            (ev_df["model_id"] == "ensemble_lstm")
            & (ev_df["judge_id"] == "studentized_event_margin")
            & np.isclose(ev_df["coverage"], 0.05)
        ]["false_accept_rate"].mean()
    )
    ax_a.set_title("(a) Multi-Family Event Ranking (bad_event)", fontweight="bold", pad=10)
    ax_a.set_xlabel("Coverage (accepted share)")
    ax_a.set_ylabel("Event False-Accept Rate (FAR)")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(x_labels)
    ax_a.set_xlim(-0.35, 4.35)
    ax_a.set_ylim(-0.02, 0.72)
    ax_a.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#DCE1E5", fontsize=7.0)

    # Panel (b): Calibrator comparison on pooled 'all' test scenarios (alpha = 0.10)
    ax_b = axes[1]
    ax_b.set_facecolor("#FAFAFA")
    methods = [
        ("rcps_marginal", "Binary\nRCPS"),
        ("ltt_conditional_fsd", "Binary\nLTT"),
        ("weighted_ltt_fsd", "Weighted\nLTT"),
        ("bonferroni_split_conformal", "Bonf.\nConf."),
        ("weighted_split_conformal", "Weighted\nConf."),
        ("coverage_adaptive_conformal", "Cov-Adapt.\nConf."),
    ]
    bx = np.arange(len(methods), dtype=float)
    w = 0.36
    lstm_all_fars, lstm_all_covs = [], []
    res_all_fars, res_all_covs = [], []
    for meth, _ in methods:
        l_sub = sel_df[(sel_df["model_id"] == "ensemble_lstm") & (sel_df["split"] == "all") & (sel_df["method_id"] == meth)]
        r_sub = sel_df[(sel_df["model_id"] == "ensemble_res_mlp") & (sel_df["split"] == "all") & (sel_df["method_id"] == meth)]
        lstm_all_fars.append(float(l_sub["conditional_far"].dropna().mean()) if not l_sub["conditional_far"].dropna().empty else 0.0)
        lstm_all_covs.append(float(l_sub["coverage"].mean()))
        res_all_fars.append(float(r_sub["conditional_far"].dropna().mean()) if not r_sub["conditional_far"].dropna().empty else 0.0)
        res_all_covs.append(float(r_sub["coverage"].mean()))

    bars_l = ax_b.bar(bx - w / 2, lstm_all_fars, w, label="ensemble_lstm", color="#1B9E77", zorder=3)
    bars_r = ax_b.bar(bx + w / 2, res_all_fars, w, label="ensemble_res_mlp", color="#2E86C1", zorder=3)
    ax_b.axhline(0.10, color="#C0392B", linestyle="--", linewidth=1.3, zorder=4, label="Target cond. FAR (alpha = 0.10)")
    for bar, cov in zip(bars_l, lstm_all_covs, strict=True):
        ly = bar.get_height() + 0.008
        if 0.084 <= ly <= 0.105:
            ly = 0.108
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            ly,
            f"{cov:.0%}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#145A32",
        )
    for bar, cov in zip(bars_r, res_all_covs, strict=True):
        ly = bar.get_height() + 0.008
        if 0.084 <= ly <= 0.105:
            ly = 0.108
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            ly,
            f"{cov:.0%}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#1B4F72",
        )
    ax_b.set_title("(b) Pooled Conditional FAR & Coverage (all splits)", fontweight="bold", pad=10)
    ax_b.set_xticks(bx)
    ax_b.set_xticklabels([lbl for _, lbl in methods])
    ax_b.set_ylabel("Conditional FAR P(bad | accept)")
    ax_b.set_ylim(0.0, 0.37)
    ax_b.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#DCE1E5", fontsize=7.0)

    # Panel (c): Per-shift conditional FAR — Bonferroni vs. Coverage-Adaptive Conformal (both families)
    ax_c = axes[2]
    ax_c.set_facecolor("#FAFAFA")
    splits = [
        ("judge_test_dry_holdout", "Dry\nholdout"),
        ("judge_test_dry_control", "Dry\ncontrol"),
        ("judge_test_rain", "Rain\nnominal"),
        ("judge_test_rain_control", "Rain +\ncontrol"),
    ]
    cx = np.arange(len(splits), dtype=float)
    cw = 0.20
    offsets = [-1.5 * cw, -0.5 * cw, 0.5 * cw, 1.5 * cw]
    series_c = [
        ("ensemble_lstm", "bonferroni_split_conformal", "LSTM Bonf.", "#A3E4D7", "#145A32"),
        ("ensemble_lstm", "coverage_adaptive_conformal", "LSTM Cov-Adapt.", "#145A32", "#145A32"),
        ("ensemble_res_mlp", "bonferroni_split_conformal", "ResMLP Bonf.", "#AED6F1", "#1B4F72"),
        ("ensemble_res_mlp", "coverage_adaptive_conformal", "ResMLP Cov-Adapt.", "#1B4F72", "#1B4F72"),
    ]
    summary_c: dict[str, float] = {}
    for offset, (model_id, meth, label, color, txt_color) in zip(offsets, series_c, strict=True):
        vals, covs, empty_flags = [], [], []
        for sp, _ in splits:
            sub = sel_df[(sel_df["model_id"] == model_id) & (sel_df["split"] == sp) & (sel_df["method_id"] == meth)]
            valid = sub["conditional_far"].dropna()
            cov = float(sub["coverage"].mean())
            if valid.empty:
                vals.append(0.0)
                empty_flags.append(True)
            else:
                vals.append(float(valid.mean()))
                empty_flags.append(False)
            covs.append(cov)
        if meth == "coverage_adaptive_conformal":
            summary_c[f"{model_id}_rain_cond_far"] = vals[2]
            summary_c[f"{model_id}_rain_ctrl_cov"] = covs[3]
        bars = ax_c.bar(cx + offset, vals, cw, label=label, color=color, edgecolor=txt_color, linewidth=0.6, zorder=3)
        for bar, cov, is_empty in zip(bars, covs, empty_flags, strict=True):
            if is_empty:
                txt = "abs."
            elif cov < 0.01:
                txt = "<1%"
            else:
                txt = f"{cov:.0%}"
            ly = bar.get_height() + 0.006
            if 0.088 <= ly <= 0.105:
                ly = 0.108
            ax_c.text(
                bar.get_x() + bar.get_width() / 2,
                ly,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.0,
                color=txt_color,
                rotation=0,
            )

    ax_c.axhline(0.10, color="#C0392B", linestyle="--", linewidth=1.3, zorder=4, label="alpha = 0.10")
    ax_c.set_title("(c) Per-Shift Conditional FAR (Bonf. vs. Cov-Adapt.)", fontweight="bold", pad=10)
    ax_c.set_xticks(cx)
    ax_c.set_xticklabels([lbl for _, lbl in splits])
    ax_c.set_ylabel("Conditional FAR P(bad | accept)")
    ax_c.set_ylim(0.0, 0.255)
    ax_c.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#DCE1E5", fontsize=6.6)

    fig.text(
        0.5,
        0.008,
        "Post-freeze BSM1 follow-up (10 seeds, 2,000 test scenarios/seed; recurrent ensemble_lstm vs. Markovian ensemble_res_mlp; bar labels = test coverage %)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#566573",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.99))

    out_png = Path(output_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return {
        "output_png": str(out_png),
        "ensemble_lstm_studentized_far_005": lstm_005,
        "ensemble_res_mlp_studentized_far_005": res_005,
        "ensemble_lstm_cov_adapt_all_far": lstm_all_fars[-1],
        "ensemble_res_mlp_cov_adapt_all_far": res_all_fars[-1],
        **summary_c,
    }


def build_multidomain_figure(
    bsm1_ranking_csv: str | Path = "results/v3/stage_b_followup/ranking_results.csv",
    bsm1_selective_csv: str | Path = "results/v3/stage_b_followup/selective_risk_results.csv",
    uva_ranking_csv: str | Path = "results/v3/uva_padova/ranking_results.csv",
    uva_selective_csv: str | Path = "results/v3/uva_padova/selective_risk_results.csv",
    pybamm_ranking_csv: str | Path = "results/v3/pybamm_battery/ranking_results.csv",
    pybamm_selective_csv: str | Path = "results/v3/pybamm_battery/selective_risk_results.csv",
    output_png: str | Path = "docs/v3/figures/multidomain_summary.png",
) -> dict[str, Any]:
    """Render 2x3 cross-domain summary figure across BSM1, UVa/Padova T1D, and PyBaMM SPMe."""
    domain_specs = [
        (
            "bsm1",
            "BSM1 Wastewater\n(136-state ODE; 5 effluent limits)",
            pd.read_csv(Path(bsm1_ranking_csv)),
            pd.read_csv(Path(bsm1_selective_csv)),
            "judge_test_rain_control",
        ),
        (
            "uva_padova",
            "UVa/Padova Type 1 Diabetes\n(1D CGM / 13 ODE states; hypo/hyper)",
            pd.read_csv(Path(uva_ranking_csv)),
            pd.read_csv(Path(uva_selective_csv)),
            "judge_test_dosing_shift",
        ),
        (
            "pybamm_battery",
            "PyBaMM Li-Ion SPMe Battery\n(3D [V, T, eta] PDE; V/T/plating)",
            pd.read_csv(Path(pybamm_ranking_csv)),
            pd.read_csv(Path(pybamm_selective_csv)),
            "judge_test_fast_charge",
        ),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.9,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.6,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.3))
    fig.patch.set_facecolor("white")

    rank_series = [
        ("ensemble_lstm", "random_baseline", "Random (LSTM ens.)", "#4D4D4D", "--", "o", 1.5),
        ("ensemble_lstm", "support_only", "Input support (LSTM)", "#C0392B", ":", "^", 1.8),
        ("ensemble_lstm", "uncertainty_only", "Global unc. (LSTM)", "#D95F02", "-.", "s", 1.8),
        ("ensemble_res_mlp", "studentized_event_margin", "Stud. event margin (ResMLP)", "#2471A3", "--", "s", 2.1),
        ("ensemble_lstm", "studentized_event_margin", "Stud. event margin (LSTM)", "#145A32", "-", "D", 2.4),
    ]
    methods = [
        ("rcps_marginal", "Binary\nRCPS"),
        ("ltt_conditional_fsd", "Binary\nLTT"),
        ("bonferroni_split_conformal", "Bonf.\nConf."),
        ("weighted_split_conformal", "Weighted\nConf."),
        ("coverage_adaptive_conformal", "Cov-Adapt.\nConf."),
    ]

    panel_letters = [("a", "d"), ("b", "e"), ("c", "f")]
    metrics: dict[str, Any] = {}

    for col, ((dom_id, dom_title, rank_df, sel_df, _), (top_let, bot_let)) in enumerate(
        zip(domain_specs, panel_letters, strict=True)
    ):
        # Row 0: Risk-coverage ranking curves on bad_event
        ax_top = axes[0, col]
        ax_top.set_facecolor("#FAFAFA")
        ax_top.axvspan(2.0, 12.0, color="#EAF2F8", alpha=0.85, zorder=0)
        ax_top.axvline(12.0, color="#95A5A6", linestyle=":", linewidth=1.0, zorder=1)
        ev = rank_df[rank_df["badness_target"] == "bad_event"]
        covs = sorted(c for c in ev["coverage"].unique() if c <= 0.801)
        xs = np.array(covs, dtype=float) * 100.0
        for model_id, judge_id, label, color, ls, marker, lw in rank_series:
            sub = ev[(ev["model_id"] == model_id) & (ev["judge_id"] == judge_id)]
            ys = [float(sub[np.isclose(sub["coverage"], c)]["false_accept_rate"].mean()) for c in covs]
            ax_top.plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=4.6, zorder=3)

        lstm_005 = float(
            ev[(ev["model_id"] == "ensemble_lstm") & (ev["judge_id"] == "studentized_event_margin") & np.isclose(ev["coverage"], 0.05)]["false_accept_rate"].mean()
        )
        res_005 = float(
            ev[(ev["model_id"] == "ensemble_res_mlp") & (ev["judge_id"] == "studentized_event_margin") & np.isclose(ev["coverage"], 0.05)]["false_accept_rate"].mean()
        )
        rand_005 = float(
            ev[(ev["model_id"] == "ensemble_lstm") & (ev["judge_id"] == "random_baseline") & np.isclose(ev["coverage"], 0.05)]["false_accept_rate"].mean()
        )
        ax_top.set_title(f"({top_let}) {dom_title}", fontweight="bold", pad=8)
        ax_top.set_xlabel("Coverage (% accepted)")
        if col == 0:
            ax_top.set_ylabel("Event False-Accept Rate (FAR)")
        ax_top.set_xlim(1.0, 83.0)
        ax_top.set_xticks([5, 10, 25, 50, 75])
        ax_top.set_xticklabels(["5%", "10%", "25%", "50%", "75%"])
        ax_top.set_ylim(-0.02, 0.54)
        ax_top.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)

        # Row 1: Pooled selective risk control across all 4 test splits (alpha = 0.10)
        ax_bot = axes[1, col]
        ax_bot.set_facecolor("#FAFAFA")
        bx = np.arange(len(methods), dtype=float)
        w = 0.36
        l_fars, l_covs, l_empty = [], [], []
        r_fars, r_covs, r_empty = [], [], []
        for meth, _ in methods:
            ls_sub = sel_df[(sel_df["model_id"] == "ensemble_lstm") & (sel_df["split"] == "all") & (sel_df["method_id"] == meth)]
            rs_sub = sel_df[(sel_df["model_id"] == "ensemble_res_mlp") & (sel_df["split"] == "all") & (sel_df["method_id"] == meth)]
            lv = ls_sub["conditional_far"].dropna()
            rv = rs_sub["conditional_far"].dropna()
            l_empty.append(lv.empty)
            r_empty.append(rv.empty)
            l_fars.append(0.0 if lv.empty else float(lv.mean()))
            r_fars.append(0.0 if rv.empty else float(rv.mean()))
            l_covs.append(float(ls_sub["coverage"].mean()))
            r_covs.append(float(rs_sub["coverage"].mean()))

        bars_l = ax_bot.bar(bx - w / 2, l_fars, w, label="ensemble_lstm", color="#1B9E77", zorder=3)
        bars_r = ax_bot.bar(bx + w / 2, r_fars, w, label="ensemble_res_mlp", color="#2E86C1", zorder=3)
        ax_bot.axhline(0.10, color="#C0392B", linestyle="--", linewidth=1.3, zorder=4, label="Target cond. FAR (alpha = 0.10)")

        for bars, cov_arr, empty_arr, tcol in (
            (bars_l, l_covs, l_empty, "#145A32"),
            (bars_r, r_covs, r_empty, "#1B4F72"),
        ):
            for bar, cov, is_emp in zip(bars, cov_arr, empty_arr, strict=True):
                txt = "abs." if is_emp else ("<1%" if cov < 0.01 else f"{cov:.0%}")
                ly = bar.get_height() + 0.008
                if 0.086 <= ly <= 0.106:
                    ly = 0.109
                ax_bot.text(
                    bar.get_x() + bar.get_width() / 2,
                    ly,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color=tcol,
                )

        ax_bot.set_title(f"({bot_let}) Selective Risk Control — {dom_id} (pooled test splits)", fontweight="bold", pad=8)
        ax_bot.set_xticks(bx)
        ax_bot.set_xticklabels([lbl for _, lbl in methods])
        if col == 0:
            ax_bot.set_ylabel("Conditional FAR P(bad | accept)")
        ax_bot.set_ylim(0.0, 0.38)
        ax_bot.grid(axis="y", color="#DCE1E5", linewidth=0.7, zorder=0)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

        metrics[dom_id] = {
            "lstm_random_far_005": rand_005,
            "lstm_studentized_far_005": lstm_005,
            "res_mlp_studentized_far_005": res_005,
            "lstm_rcps_all_far": l_fars[0],
            "lstm_bonf_all_far": l_fars[2],
            "lstm_weighted_all_far": l_fars[3],
            "lstm_cov_adapt_all_cov": l_covs[4],
        }

    top_h, top_l = axes[0, 0].get_legend_handles_labels()
    fig.legend(top_h, top_l, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=5, frameon=False, columnspacing=1.2)
    bot_h, bot_l = axes[1, 0].get_legend_handles_labels()
    fig.legend(bot_h, bot_l, loc="lower center", bbox_to_anchor=(0.5, 0.032), ncol=3, frameon=False, columnspacing=1.8)
    fig.text(
        0.5,
        0.007,
        "10-seed cross-domain benchmark (4,400 test rollouts/seed across 3 physical domains; recurrent ensemble_lstm vs. Markovian ensemble_res_mlp; bar labels = test coverage %, abs. = safe abstention)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#566573",
    )
    fig.tight_layout(rect=(0.0, 0.068, 1.0, 0.955))

    out_png = Path(output_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return {"output_png": str(out_png), "domains": metrics}
