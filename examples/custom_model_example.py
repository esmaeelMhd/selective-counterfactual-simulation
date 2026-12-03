"""Minimal custom simulator adapter example matching the SimulatorModel interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from scs.data.generate import generate_dataset
from scs.metrics.selective import risk_coverage_curve
from scs.metrics.trajectory import mae, rmse
from scs.models.base import flatten_supervised
from scs.models.user_model import UserSimulatorModel
from scs.systems.base import TrajectoryBatch
from scs.validators.support import SupportDistance


class DampedLinearUserModel(UserSimulatorModel):
    model_id = "damped_linear_user"

    def __init__(self, alpha: float = 1e-3, damping: float = 0.92) -> None:
        self.alpha = alpha
        self.damping = damping
        self.regressor = Ridge(alpha=alpha)

    def fit(self, train_batch: TrajectoryBatch) -> None:
        features, targets = flatten_supervised(train_batch)
        self.regressor.fit(features, targets)

    def predict_rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
    ) -> np.ndarray:
        del history
        initial_state, actions, disturbances = self.validate_inputs(initial_state, actions, disturbances)
        states = np.empty((len(actions) + 1, len(initial_state)), dtype=float)
        states[0] = initial_state
        for t in range(len(actions)):
            feature = np.concatenate([states[t], actions[t], disturbances[t]], axis=0)[None, :]
            delta = np.asarray(self.regressor.predict(feature)[0], dtype=float)
            states[t + 1] = states[t] + self.damping * delta
        return self.validate_rollout_output(states, initial_state, actions)


def run_example(output: str | Path) -> dict[str, object]:
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = generate_dataset(
        system_id="two_tank",
        n_train=32,
        n_id_test=8,
        n_ood_test=8,
        horizon=18,
        dt=0.1,
        seed=17,
    )
    model = DampedLinearUserModel()
    model.fit(dataset["train"])
    support = SupportDistance()
    support.fit(dataset["train"])

    rows = []
    for split in ["id_test", "ood_action_magnitude", "ood_inflow_spike", "ood_combined"]:
        batch = dataset[split]
        for idx in range(batch.n_trajectories):
            pred = model.predict_rollout(batch.states[idx, 0], batch.actions[idx], batch.disturbances[idx])
            truth = batch.states[idx]
            rows.append(
                {
                    "split": split,
                    "rmse": rmse(pred, truth),
                    "mae": mae(pred, truth),
                    "support_score": support.score(batch.actions[idx], batch.disturbances[idx]),
                }
            )

    errors = np.array([row["rmse"] for row in rows], dtype=float)
    support_scores = np.array([row["support_score"] for row in rows], dtype=float)
    id_errors = np.array([row["rmse"] for row in rows if row["split"] == "id_test"], dtype=float)
    bad_threshold = float(max(2.0 * np.quantile(id_errors, 0.95), 1e-6))

    rng = np.random.default_rng(17)
    support_curve = risk_coverage_curve(errors, support_scores, bad_threshold, [0.10, 0.25])
    random_curve = risk_coverage_curve(errors, rng.random(len(errors)), bad_threshold, [0.10, 0.25])
    summary = {
        "model_id": model.model_id,
        "n_scenarios": len(rows),
        "rmse_mean": float(np.mean(errors)),
        "bad_threshold": bad_threshold,
        "bad_share": float(np.mean(errors > bad_threshold)),
        "support_far_at_10": float(support_curve.loc[support_curve["coverage"] == 0.10, "false_accept_rate"].iloc[0]),
        "random_far_at_10": float(random_curve.loc[random_curve["coverage"] == 0.10, "false_accept_rate"].iloc[0]),
        "support_far_at_25": float(support_curve.loc[support_curve["coverage"] == 0.25, "false_accept_rate"].iloc[0]),
        "random_far_at_25": float(random_curve.loc[random_curve["coverage"] == 0.25, "false_accept_rate"].iloc[0]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the custom simulator adapter example.")
    parser.add_argument("--output", default="results/custom_model_example")
    args = parser.parse_args()
    summary = run_example(args.output)
    print(
        f"{summary['model_id']} rmse_mean={summary['rmse_mean']:.6f} "
        f"support_far@10%={summary['support_far_at_10']:.3f} "
        f"random_far@10%={summary['random_far_at_10']:.3f}"
    )


if __name__ == "__main__":
    main()
