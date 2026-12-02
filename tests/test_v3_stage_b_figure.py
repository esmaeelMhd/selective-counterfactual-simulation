from __future__ import annotations

import json
from pathlib import Path

import pytest

from scs.reports.v3_plots import build_event_aware_figure, build_stage_b_hero_figure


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
    assert summary["ensemble_conformal_far_005"] == pytest.approx(0.0010, abs=1e-3)
    assert summary["ensemble_conformal_far_010"] == pytest.approx(0.0080, abs=1e-3)
    assert summary["ensemble_conformal_far_025"] == pytest.approx(0.0744, abs=1e-3)
