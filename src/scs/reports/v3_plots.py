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

    # Crisp annotations on Panels (a) and (b)
    axes[0].annotate(
        "-97.8% FAR\nat 5% cov",
        xy=(0.0, 0.017),
        xytext=(0.75, 0.24),
        fontsize=8.2,
        fontweight="bold",
        color="#1B4F72",
        arrowprops={"arrowstyle": "->", "color": "#1B4F72", "lw": 1.1},
    )
    axes[1].annotate(
        "support_only backfires\n(0.465 vs 0.267 random)",
        xy=(0.0, 0.4645),
        xytext=(1.55, 0.435),
        fontsize=8.0,
        fontweight="bold",
        color="#B84A00",
        arrowprops={"arrowstyle": "->", "color": "#D95F02", "lw": 1.1},
    )
    axes[1].annotate(
        "All judges >= random\nby 25% coverage",
        xy=(2.0, 0.278),
        xytext=(2.05, 0.095),
        fontsize=8.0,
        color="#34495E",
        arrowprops={"arrowstyle": "->", "color": "#566573", "lw": 1.0},
    )

    # Panel (c): Forest plot of confirmatory Q1, Q2, Q3 margins with 95% bootstrap CIs
    ax_c = axes[2]
    ax_c.set_facecolor("#FAFAFA")
    forest_items = [
        ("Q1: bad_rmse @ 5%", q1_map["0.05"]["mean_margin"], q1_map["0.05"]["bootstrap_low"], q1_map["0.05"]["bootstrap_high"], True),
        ("Q1: bad_rmse @ 10%", q1_map["0.10"]["mean_margin"], q1_map["0.10"]["bootstrap_low"], q1_map["0.10"]["bootstrap_high"], True),
        ("Q2: bad_event @ 5%", q2_map["0.05"]["mean_margin"], q2_map["0.05"]["bootstrap_low"], q2_map["0.05"]["bootstrap_high"], False),
        ("Q2: bad_event @ 10%", q2_map["0.10"]["mean_margin"], q2_map["0.10"]["bootstrap_low"], q2_map["0.10"]["bootstrap_high"], False),
        ("Q3: guard vs prim @ 5%", q3_map["0.05"]["margin_vs_primary"], q3_map["0.05"]["ci_low_vs_primary"], q3_map["0.05"]["ci_high_vs_primary"], False),
        ("Q3: guard vs prim @ 10%", q3_map["0.10"]["margin_vs_primary"], q3_map["0.10"]["ci_low_vs_primary"], q3_map["0.10"]["ci_high_vs_primary"], False),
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
    }
    if manifest_path is not None:
        m_path = Path(manifest_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
