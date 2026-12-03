"""Run the post-freeze event-aware refusal diagnostic on cached Stage B BSM1 splits."""

from __future__ import annotations

import argparse

from scs.experiments.event_aware import run_stage_b_event_aware_diagnostic


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-freeze event-aware refusal diagnostic on BSM1 Stage B.")
    parser.add_argument("--config", default="configs/v3/stage_b.yaml")
    parser.add_argument("--stage-b-results", default="results/v3/stage_b/stage_b_results.csv")
    parser.add_argument("--output", default="results/v3/stage_b_event_aware")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()
    out = run_stage_b_event_aware_diagnostic(
        config_path=args.config,
        stage_b_results_csv=args.stage_b_results,
        output_dir=args.output,
        workers=args.workers,
        alpha=args.alpha,
    )
    print(f"wrote {out['results']} and {out['summary']}")


if __name__ == "__main__":
    main()
