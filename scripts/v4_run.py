from __future__ import annotations

import argparse

from scs.experiments.v4 import run_v4_spike


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a v4.0 Track A exploratory world-model refusal spike.")
    parser.add_argument("--config", default="configs/v4/hopper_spike.yaml")
    parser.add_argument("--output", default="results/v4/hopper_spike")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="CPU worker processes for model training (0 = all CPU cores, 1 = sequential).",
    )
    args = parser.parse_args()
    result = run_v4_spike(args.config, args.output, workers=args.workers)
    print(
        f"all_gates_passed={result['all_gates_passed']} runtime_seconds={result['runtime_seconds']:.1f} "
        f"report={result['report']} gates={result['gates']}"
    )


if __name__ == "__main__":
    main()
