from __future__ import annotations

import argparse

from scs.reports.v3_plots import build_stage_b_hero_figure


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v3 confirmatory Stage B 3-panel hero figure.")
    parser.add_argument("--results", default="results/v3/stage_b/stage_b_results.csv")
    parser.add_argument("--config", default="configs/v3/stage_b.yaml")
    parser.add_argument("--output", default="docs/v3/figures/stage_b_hero.png")
    parser.add_argument("--manifest", default="docs/v3/figures/stage_b_hero_manifest.json")
    args = parser.parse_args()
    summary = build_stage_b_hero_figure(
        results_csv=args.results,
        config_path=args.config,
        output_png=args.output,
        manifest_path=args.manifest,
    )
    print(f"wrote {summary['output_png']} (commit={summary['git_commit'][:7]}, protocol={summary['protocol_sha256'][:12]})")


if __name__ == "__main__":
    main()
