from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.v3_build_stage_b_figure import main as build_figures_main
from scs.reports.v3_plots import (
    build_event_aware_figure,
    build_followup_figure,
    build_multidomain_figure,
    build_stage_b_hero_figure,
)


def test_build_stage_b_hero_figure_writes_png_and_verified_manifest(tmp_path: Path) -> None:
    png_path = tmp_path / "stage_b_hero.png"
    manifest_path = tmp_path / "stage_b_hero_manifest.json"
    summary = build_stage_b_hero_figure(
        results_csv="results/v3/stage_b/stage_b_results.csv",
        config_path="configs/v3/stage_b.yaml",
        output_png=png_path,
        manifest_path=manifest_path,
    )
    assert png_path.is_file() and png_path.stat().st_size > 10_000
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert summary["protocol_sha256"] == manifest["protocol_sha256"]
    assert manifest["git_commit"] == "692e15ae6f9f5c664439519cb959485372a16335"
    assert manifest["git_dirty"] is False
    assert manifest["q1_bad_rmse"]["0.05"]["mean_margin"] == pytest.approx(0.7530, abs=1e-3)
    assert manifest["q1_bad_rmse"]["0.10"]["mean_margin"] == pytest.approx(0.7423, abs=1e-3)
    assert manifest["q2_bad_event"]["0.05"]["mean_margin"] == pytest.approx(0.0628, abs=1e-3)
    assert manifest["q2_bad_event"]["0.10"]["mean_margin"] == pytest.approx(0.0425, abs=1e-3)
    assert manifest["q3_event_guard"]["0.05"]["margin_vs_primary"] == pytest.approx(-0.0020, abs=1e-3)
    assert manifest["q3_event_guard"]["0.10"]["margin_vs_primary"] == pytest.approx(-0.0220, abs=1e-3)
    assert manifest["diagnostics"]["support_only_bad_event_far_005_ensemble"] == pytest.approx(0.4710, abs=1e-3)
    assert manifest["diagnostics"]["uncertainty_only_bad_event_far_005_ensemble"] == pytest.approx(0.0660, abs=1e-3)


def test_build_event_aware_figure_writes_png_and_matches_diagnostic_far(tmp_path: Path) -> None:
    png_path = tmp_path / "stage_b_event_aware.png"
    summary = build_event_aware_figure(output_png=png_path)
    assert png_path.is_file() and png_path.stat().st_size > 10_000
    assert summary["ensemble_conformal_far_005"] == pytest.approx(0.0020, abs=5e-4)
    assert summary["ensemble_conformal_far_010"] == pytest.approx(0.0075, abs=5e-4)
    assert summary["ensemble_conformal_far_025"] == pytest.approx(0.0770, abs=5e-4)
    assert 0.0 <= summary["ensemble_marginal_risk_rain_control"] <= 0.10
    assert summary["lstm_marginal_risk_rain_control"] > 0.10


def test_cli_redirected_output_does_not_clobber_default_event_aware_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default_ea = Path("docs/v3/figures/stage_b_event_aware.png")
    mtime_before = default_ea.stat().st_mtime_ns
    out_hero = tmp_path / "hero.png"
    out_manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v3_build_stage_b_figure.py",
            "--output",
            str(out_hero),
            "--manifest",
            str(out_manifest),
        ],
    )
    build_figures_main()
    assert out_hero.is_file()
    assert out_manifest.is_file()
    assert (tmp_path / "stage_b_event_aware.png").is_file()
    assert (tmp_path / "stage_b_followup.png").is_file()
    assert (tmp_path / "multidomain_summary.png").is_file()
    assert default_ea.stat().st_mtime_ns == mtime_before


def test_build_followup_figure_writes_png_and_matches_csv(tmp_path: Path) -> None:
    png_path = tmp_path / "stage_b_followup.png"
    summary = build_followup_figure(output_png=png_path)
    assert png_path.is_file() and png_path.stat().st_size > 10_000
    assert summary["ensemble_lstm_studentized_far_005"] < 0.01
    assert summary["ensemble_res_mlp_studentized_far_005"] < 0.05
    assert summary["ensemble_lstm_cov_adapt_all_far"] < 0.10
    assert summary["ensemble_res_mlp_cov_adapt_all_far"] < 0.10
    assert summary["ensemble_lstm_rain_ctrl_cov"] == pytest.approx(0.0, abs=1e-6)


def test_build_multidomain_figure_writes_png_and_matches_csv(tmp_path: Path) -> None:
    png_path = tmp_path / "multidomain_summary.png"
    summary = build_multidomain_figure(output_png=png_path)
    assert png_path.is_file() and png_path.stat().st_size > 20_000
    assert set(summary["domains"]) == {"bsm1", "uva_padova", "pybamm_battery"}
    for dom_metrics in summary["domains"].values():
        assert dom_metrics["lstm_studentized_far_005"] < dom_metrics["lstm_random_far_005"] - 0.10


def test_stage_b_and_event_aware_annotations_follow_csv_data(tmp_path: Path) -> None:
    sb = pd.read_csv("results/v3/stage_b/stage_b_results.csv")
    sup_mask = (
        (sb["eligible"] == True)
        & (sb["badness_target"] == "bad_event")
        & (sb["judge_id"] == "support_only")
        & np.isclose(sb["coverage"], 0.05)
    )
    sb.loc[sup_mask, "false_accept_rate"] = 0.333
    sb_path = tmp_path / "stage_b_perturbed.csv"
    sb.to_csv(sb_path, index=False)

    hero_summary = build_stage_b_hero_figure(
        results_csv=sb_path,
        config_path="configs/v3/stage_b.yaml",
        output_png=tmp_path / "hero.png",
        manifest_path=None,
    )
    assert "0.333" in hero_summary["annotations"]["support_backfire_label"]
    assert "0.465" not in hero_summary["annotations"]["support_backfire_label"]

    ea = pd.read_csv("results/v3/stage_b_event_aware/event_aware_results.csv")
    conf_mask = (ea["model_id"] == "ensemble_lstm") & (ea["judge_id"] == "conformal_event_margin")
    ea.loc[conf_mask & np.isclose(ea["coverage"], 0.05), "false_accept_rate"] = 0.021
    ea.loc[conf_mask & np.isclose(ea["coverage"], 0.10), "false_accept_rate"] = 0.042
    ea.loc[conf_mask & np.isclose(ea["coverage"], 0.25), "false_accept_rate"] = 0.111
    ea_path = tmp_path / "ea_perturbed.csv"
    ea.to_csv(ea_path, index=False)

    ea_summary = build_event_aware_figure(
        event_aware_csv=ea_path,
        conformal_csv="results/v3/stage_b_event_aware/conformal_split_abstention.csv",
        stage_b_csv="results/v3/stage_b/stage_b_results.csv",
        output_png=tmp_path / "ea.png",
    )
    assert ea_summary["annotation_label"] == "0.021 @ 5%, 0.042 @ 10%, 0.111 @ 25%"
