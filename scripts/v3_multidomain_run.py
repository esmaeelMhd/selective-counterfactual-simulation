"""Run multi-domain partially-observed counterfactual refusal benchmarks (UVa/Padova, PyBaMM)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scs.experiments.multidomain import run_multidomain_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["uva_padova", "pybamm_battery"],
        choices=["uva_padova", "pybamm_battery"],
        help="Systems to benchmark (default: uva_padova pybamm_battery).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="Random seeds (default: 0..9).")
    parser.add_argument("--workers", type=int, default=0, help="Worker processes (0 = auto, 1 = sequential).")
    parser.add_argument("--alpha", type=float, default=0.10, help="Target risk level alpha (default: 0.10).")
    parser.add_argument("--delta", type=float, default=0.10, help="PAC confidence failure level delta (default: 0.10).")
    parser.add_argument("--no-cache", action="store_true", help="Disable dataset and rollout caching.")
    args = parser.parse_args(argv)

    for system_id in args.systems:
        out = run_multidomain_benchmark(
            system_id,
            seeds=args.seeds,
            workers=args.workers,
            alpha=args.alpha,
            delta=args.delta,
            use_cache=not args.no_cache,
        )
        data = out["data"]
        print(f"\n=== {system_id} ({len(args.seeds)} seeds) ===", flush=True)
        for model_id, info in data["eligibility"].items():
            print(
                f"  elig {model_id:18s} ({info['family']:18s}): "
                f"id_rmse={info['id_rmse_mean']:.4f} +/- {info['id_rmse_std']:.4f} eligible={info['eligible']}",
                flush=True,
            )
        print(f"  wrote {out['summary']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
