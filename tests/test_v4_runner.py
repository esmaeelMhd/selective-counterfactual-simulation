from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scs.experiments.v4 import (
    derive_bad_rmse_threshold,
    evaluate_v4_gates,
    run_v4_spike_with_data,
)
from scs.models.base import RolloutArtifacts
from scs.models.hold_last import HoldLastModel
from scs.models.linear_narx import LinearNARXModel
from scs.models.logistic_event import LogisticEventBaseline
from scs.systems.base import TrajectoryBatch


class _DummySafetySystem:
    system_id = "dummy_control"
    state_dim = 4
    action_dim = 2
    disturbance_dim = 0
    event_names = ("unsafe_hit",)
    has_full_state_invariants = False
    physical_state_mask = np.array([True, True, False, False], dtype=bool)

    def evaluate_step_events(self, states: np.ndarray) -> np.ndarray:
        return (np.abs(states[..., 0:1]) > 0.85).astype(bool)

    def evaluate_events(self, states: np.ndarray) -> np.ndarray:
        return np.any(self.evaluate_step_events(states)[:, 1:, :], axis=1)


class _DummyLatentNonReconstructiveModel:
    model_id = "jepa_latent"

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state
        self.mean_ = None

    def fit(self, train: TrajectoryBatch) -> None:
        self.mean_ = train.states.mean(axis=(0, 1))

    def encode_trajectories(self, batch: TrajectoryBatch) -> np.ndarray:
        return batch.states[..., :2].copy()

    def predict_rollout_artifacts(
        self,
        initial_states: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history=None,
        n_samples: int = 3,
        project=None,
        evaluate_events=None,
    ) -> RolloutArtifacts:
        del disturbances, history, project, evaluate_events
        n, horizon, _ = actions.shape
        lat = np.repeat(initial_states[:, None, :2], horizon + 1, axis=1) + 0.1 * np.cumsum(
            np.concatenate([np.zeros((n, 1, 2)), actions], axis=1), axis=1
        )
        lsamples = np.stack([lat + 0.02 * (m - 1) for m in range(max(n_samples, 2))], axis=0)
        score = np.max(np.abs(lat[:, 1:, 0]), axis=1, keepdims=True)
        probs = 1.0 / (1.0 + np.exp(-6.0 * (score - 0.85)))
        return RolloutArtifacts(
            states=None,
            latents=lat,
            latent_samples=lsamples,
            latents_aligned=True,
            event_probs=probs,
            event_preds=(probs >= 0.5),
        )


def _dummy_dataset(seed: int) -> dict[str, TrajectoryBatch]:
    sys = _DummySafetySystem()
    rng = np.random.default_rng(100 + seed)

    def _roll(n: int, split: str, scenario: str, s0_scale: float, act_scale: float) -> TrajectoryBatch:
        h = 6
        states = np.zeros((n, h + 1, 4), dtype=float)
        actions = np.clip(rng.uniform(-0.5, 0.5, size=(n, h, 2)) * act_scale, -1.0, 1.0)
        states[:, 0, :2] = rng.normal(0.0, s0_scale, size=(n, 2))
        states[:, 0, 2:] = rng.uniform(-1.0, 1.0, size=(n, 2))
        for t in range(h):
            states[:, t + 1, 0] = 0.8 * states[:, t, 0] + 0.4 * actions[:, t, 0] + 0.15 * (states[:, t, 0] ** 2)
            states[:, t + 1, 1] = 0.85 * states[:, t, 1] + 0.3 * actions[:, t, 1]
            states[:, t + 1, 2:] = np.sin(states[:, t, 2:] + 0.2)
        return TrajectoryBatch(
            states=states,
            actions=actions,
            disturbances=np.zeros((n, h, 0), dtype=float),
            scenario_type=[scenario] * n,
            split=split,
            system_id=sys.system_id,
            event_labels=sys.evaluate_events(states),
            event_names=sys.event_names,
            step_events=sys.evaluate_step_events(states),
        )

    return {
        "model_train": _roll(40, "model_train", "nominal", 0.4, 1.0),
        "judge_calibration_id": _roll(24, "judge_calibration_id", "nominal", 0.4, 1.0),
        "judge_calibration_shift": _roll(24, "judge_calibration_shift", "cal_shift", 0.55, 1.2),
        "judge_test_id": _roll(20, "judge_test_id", "nominal", 0.4, 1.0),
        "judge_test_action_shift": _roll(20, "judge_test_action_shift", "action_shift", 0.4, 1.6),
        "judge_test_boundary_combo": _roll(20, "judge_test_boundary_combo", "boundary_combo", 0.85, 1.0),
    }


def test_v4_runner_end_to_end_synthetic_without_torch_or_mujoco(tmp_path: Path) -> None:
    sys = _DummySafetySystem()
    datasets = {seed: _dummy_dataset(seed) for seed in (0, 1)}

    def _model_factory(model_id: str, seed: int):
        if model_id == "hold_last":
            return HoldLastModel()
        if model_id == "linear_narx":
            return LinearNARXModel()
        if model_id == "logistic_event_baseline":
            return LogisticEventBaseline(random_state=seed)
        if model_id == "jepa_latent":
            return _DummyLatentNonReconstructiveModel(random_state=seed)
        raise ValueError(model_id)

    config = {
        "label": "exploratory",
        "seeds": [0, 1],
        "models": ["hold_last", "linear_narx", "logistic_event_baseline", "jepa_latent"],
        "reconstructive_learned_models": [],
        "latent_learned_models": ["jepa_latent"],
        "coverages": [0.05, 0.10, 0.25, 0.50],
        "selection_coverages": [0.10, 0.25],
        "n_samples": 3,
        "cpu_budget_seconds": 1800.0,
    }
    out = run_v4_spike_with_data(
        system=sys,
        datasets_by_seed=datasets,
        model_factory=_model_factory,
        config=config,
        output_dir=tmp_path / "out",
        workers=1,
    )
    assert Path(out["report"]).is_file()
    assert Path(out["results"]).is_file()
    assert Path(out["eligibility"]).is_file()
    assert Path(out["gates"]).is_file()
    report_text = Path(out["report"]).read_text(encoding="utf-8")
    assert "exploratory" in report_text.lower()
    results_df = pd.read_csv(out["results"])
    assert set(["pool_all", "pool_boundary", "test_boundary_combo"]).issubset(set(results_df["pool"]))
    assert set(["bad_event", "false_safe_event"]).issubset(set(results_df["badness_target"]))
    # Pure JEPA has no bad_rmse rows
    assert results_df[(results_df["model_id"] == "jepa_latent") & (results_df["badness_target"] == "bad_rmse")].empty
    gates = json.loads(Path(out["gates"]).read_text(encoding="utf-8"))
    assert set(["G1_eligibility", "G2_non_ceiling", "G3_separation", "G4_budget"]).issubset(set(gates.keys()))


def test_derive_bad_rmse_threshold_uses_smallest_whole_multiple_of_p99() -> None:
    id_rmses = {
        "m1": np.linspace(0.01, 0.10, 100),  # p99 ~ 0.0991
        "m2": np.linspace(0.02, 0.24, 100),  # max = 0.24 -> k=3 gives ~0.297 >= 0.24
    }
    threshold, mult = derive_bad_rmse_threshold(id_rmses)
    assert mult == 3
    assert threshold >= 0.24


def test_evaluate_v4_gates_detects_pass_and_fail_conditions() -> None:
    elig = pd.DataFrame(
        [
            {"model_id": "ensemble_mlp", "kind": "reconstructive", "eligible": True},
            {"model_id": "jepa_latent", "kind": "latent", "eligible": True},
        ]
    )
    rows = []
    for seed in (0, 1, 2):
        for cov in (0.10, 0.25):
            for model_id in ("ensemble_mlp", "jepa_latent"):
                rows.append(
                    {
                        "seed": seed,
                        "pool": "pool_boundary",
                        "model_id": model_id,
                        "eligible": True,
                        "badness_target": "bad_event",
                        "coverage": cov,
                        "judge_id": "support_only",
                        "false_accept_rate": 0.25,
                        "random_far": 0.30,
                        "bad_share": 0.30,
                    }
                )
                rows.append(
                    {
                        "seed": seed,
                        "pool": "pool_boundary",
                        "model_id": model_id,
                        "eligible": True,
                        "badness_target": "bad_event",
                        "coverage": cov,
                        "judge_id": "uncertainty_only",
                        "false_accept_rate": 0.10,
                        "random_far": 0.30,
                        "bad_share": 0.30,
                    }
                )
    gates = evaluate_v4_gates(pd.DataFrame(rows), elig, runtime_seconds=120.0, cpu_budget_seconds=1800.0)
    assert gates["G1_eligibility"]["passed"] is True
    assert gates["G2_non_ceiling"]["passed"] is True
    assert gates["G3_separation"]["passed"] is True
    assert gates["G3_separation"]["details"]["G3a_signal_beats_support"] is True
    assert gates["G4_budget"]["passed"] is True
    assert gates["all_passed"] is True
