"""Build Stage B confirmatory hero figure and optional post-freeze event-aware figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from scs.reports.v3_plots import build_event_aware_figure, build_stage_b_hero_figure


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage B BSM1 figures.")
    parser.add_argument("--results", default="results/v3/stage_b/stage_b_results.csv")
    parser.add_argument("--config", default="configs/v3/stage_b.yaml")
    parser.add_argument("--output", default="docs/v3/figures/stage_b_hero.png")
    parser.add_argument("--manifest", default="docs/v3/figures/stage_b_hero_manifest.json")
    parser.add_argument("--event-aware-results", default="results/v3/stage_b_event_aware/event_aware_results.csv")
    parser.add_argument("--conformal-results", default="results/v3/stage_b_event_aware/conformal_split_abstention.csv")
    parser.add_argument("--event-aware-output", default="docs/v3/figures/stage_b_event_aware.png")
    args = parser.parse_args()

    summary = build_stage_b_hero_figure(
        results_csv=args.results,
        config_path=args.config,
        output_png=args.output,
        manifest_path=args.manifest,
    )
    print(f"wrote {summary['output_png']} (commit={summary['git_commit'][:7]}, protocol={summary['protocol_sha256'][:12]})")

    if Path(args.event_aware_results).is_file() and Path(args.conformal_results).is_file():
        diag = build_event_aware_figure(
            event_aware_csv=args.event_aware_results,
            conformal_csv=args.conformal_results,
            stage_b_csv=args.results,
            output_png=args.event_aware_output,
        )
        print(f"wrote {diag['output_png']} (ensemble conformal FAR@5%={diag['ensemble_conformal_far_005']:.4f})")


if __name__ == "__main__":
    main()
