"""Build Stage B confirmatory hero figure and optional post-freeze event-aware figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from scs.reports.v3_plots import (
    build_event_aware_figure,
    build_followup_figure,
    build_multidomain_figure,
    build_stage_b_hero_figure,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage B BSM1 figures.")
    parser.add_argument("--results", default="results/v3/stage_b/stage_b_results.csv")
    parser.add_argument("--config", default="configs/v3/stage_b.yaml")
    parser.add_argument("--output", default="docs/v3/figures/stage_b_hero.png")
    parser.add_argument("--manifest", default="docs/v3/figures/stage_b_hero_manifest.json")
    parser.add_argument("--event-aware-results", default="results/v3/stage_b_event_aware/event_aware_results.csv")
    parser.add_argument("--conformal-results", default="results/v3/stage_b_event_aware/conformal_split_abstention.csv")
    parser.add_argument(
        "--event-aware-output",
        default=None,
        help="Output PNG for the event-aware figure (defaults to sibling 'stage_b_event_aware.png' of --output).",
    )
    parser.add_argument("--followup-ranking", default="results/v3/stage_b_followup/ranking_results.csv")
    parser.add_argument("--followup-selective", default="results/v3/stage_b_followup/selective_risk_results.csv")
    parser.add_argument(
        "--followup-output",
        default=None,
        help="Output PNG for the Option 3 follow-up figure (defaults to sibling 'stage_b_followup.png' of --output).",
    )
    parser.add_argument("--uva-ranking", default="results/v3/uva_padova/ranking_results.csv")
    parser.add_argument("--uva-selective", default="results/v3/uva_padova/selective_risk_results.csv")
    parser.add_argument("--pybamm-ranking", default="results/v3/pybamm_battery/ranking_results.csv")
    parser.add_argument("--pybamm-selective", default="results/v3/pybamm_battery/selective_risk_results.csv")
    parser.add_argument(
        "--multidomain-output",
        default=None,
        help="Output PNG for the 3-domain comparison figure (defaults to sibling 'multidomain_summary.png' of --output).",
    )
    args = parser.parse_args()

    summary = build_stage_b_hero_figure(
        results_csv=args.results,
        config_path=args.config,
        output_png=args.output,
        manifest_path=args.manifest,
    )
    print(f"wrote {summary['output_png']} (commit={summary['git_commit'][:7]}, protocol={summary['protocol_sha256'][:12]})")

    if Path(args.event_aware_results).is_file() and Path(args.conformal_results).is_file():
        event_aware_output = (
            args.event_aware_output
            if args.event_aware_output is not None
            else str(Path(args.output).with_name("stage_b_event_aware.png"))
        )
        diag = build_event_aware_figure(
            event_aware_csv=args.event_aware_results,
            conformal_csv=args.conformal_results,
            stage_b_csv=args.results,
            output_png=event_aware_output,
        )
        print(f"wrote {diag['output_png']} (ensemble conformal FAR@5%={diag['ensemble_conformal_far_005']:.4f})")

    if Path(args.followup_ranking).is_file() and Path(args.followup_selective).is_file():
        followup_output = (
            args.followup_output
            if args.followup_output is not None
            else str(Path(args.output).with_name("stage_b_followup.png"))
        )
        fu = build_followup_figure(
            ranking_csv=args.followup_ranking,
            selective_csv=args.followup_selective,
            output_png=followup_output,
        )
        print(
            f"wrote {fu['output_png']} "
            f"(LSTM cov-adapt FAR={fu['ensemble_lstm_cov_adapt_all_far']:.4f}, "
            f"ResMLP cov-adapt FAR={fu['ensemble_res_mlp_cov_adapt_all_far']:.4f})"
        )

    if all(
        Path(p).is_file()
        for p in (
            args.followup_ranking,
            args.followup_selective,
            args.uva_ranking,
            args.uva_selective,
            args.pybamm_ranking,
            args.pybamm_selective,
        )
    ):
        md_output = (
            args.multidomain_output
            if args.multidomain_output is not None
            else str(Path(args.output).with_name("multidomain_summary.png"))
        )
        md = build_multidomain_figure(
            bsm1_ranking_csv=args.followup_ranking,
            bsm1_selective_csv=args.followup_selective,
            uva_ranking_csv=args.uva_ranking,
            uva_selective_csv=args.uva_selective,
            pybamm_ranking_csv=args.pybamm_ranking,
            pybamm_selective_csv=args.pybamm_selective,
            output_png=md_output,
        )
        print(f"wrote {md['output_png']} (3 domains: {', '.join(sorted(md['domains']))})")


if __name__ == "__main__":
    main()
