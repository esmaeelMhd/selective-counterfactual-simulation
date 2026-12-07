"""Run the post-freeze Option 3 BSM1 follow-up (multi-family + selective risk control under shift)."""

from __future__ import annotations

import argparse

from scs.experiments.bsm1_followup import run_bsm1_followup


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Post-freeze BSM1 follow-up: multi-family eligibility & shift-aware selective risk control."
    )
    parser.add_argument("--config", default="configs/v3/stage_b.yaml")
    parser.add_argument("--stage-b-results", default="results/v3/stage_b/stage_b_results.csv")
    parser.add_argument("--output", default="results/v3/stage_b_followup")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--delta", type=float, default=0.10)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    out = run_bsm1_followup(
        config_path=args.config,
        stage_b_results_csv=args.stage_b_results,
        output_dir=args.output,
        workers=args.workers,
        alpha=args.alpha,
        delta=args.delta,
        use_cache=not args.no_cache,
    )
    print(f"wrote {out['eligibility']}, {out['ranking']}, {out['selective_risk']}, and {out['summary']}")


if __name__ == "__main__":
    main()
