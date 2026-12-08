"""System/model factories, ODE dataset dispatch, split checks, and event targets."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scs.data.generate import (
    generate_calibrated_cstr_dataset,
    generate_calibrated_heat_exchanger_dataset,
    generate_calibrated_two_tank_dataset,
)
from scs.models.ensemble_mlp import EnsembleMLPModel
from scs.models.gradient_boosted_narx import GradientBoostedNARXModel
from scs.models.hold_last import HoldLastModel
from scs.models.linear_narx import LinearNARXModel
from scs.models.mlp_state_space import MLPStateSpaceModel
from scs.systems.base import TrajectoryBatch
from scs.systems.bsm1 import BSM1System
from scs.systems.cstr import CSTRSystem
from scs.systems.heat_exchanger import HeatExchangerSystem
from scs.systems.two_tank import TwoTankSystem

SIGNAL_COLUMNS = [
    "support_distance",
    "uncertainty_score",
    "disagreement_score",
    "invariant_residual",
    "repair_amount",
]

SIMPLE_RISK_COLUMN = {
    "support_only": "support_distance",
    "uncertainty_only": "uncertainty_score",
    "disagreement_only": "disagreement_score",
    "invariant_only": "invariant_residual",
    "repair_only": "repair_amount",
}


def make_system(system_id: str):
    if system_id == "two_tank":
        return TwoTankSystem()
    if system_id == "cstr":
        return CSTRSystem()
    if system_id == "heat_exchanger":
        return HeatExchangerSystem()
    if system_id == "bsm1":
        return BSM1System()
    raise ValueError(f"unknown system_id: {system_id}")


def make_model(model_id: str, seed: int = 0):
    if model_id == "hold_last":
        return HoldLastModel()
    if model_id == "linear_narx":
        return LinearNARXModel(random_state=seed)
    if model_id == "mlp_state_space":
        return MLPStateSpaceModel(random_state=seed)
    if model_id == "ensemble_mlp":
        return EnsembleMLPModel(random_state=seed)
    if model_id == "gradient_boosted_narx":
        return GradientBoostedNARXModel(random_state=seed)
    raise ValueError(f"unknown model_id: {model_id}")


def _learned_budget(config: dict[str, Any], system_id: str | None = None) -> dict[str, Any]:
    runtime = config.get("model_runtime", {})
    if not runtime.get("early_stopping"):
        return {}
    options: dict[str, Any] = {
        "early_stopping": True,
        "validation_fraction": float(runtime.get("validation_fraction", 0.15)),
        "validation_gap": int(runtime.get("validation_gap", 0)),
        "check_every": int(runtime.get("check_every", 5)),
        "patience": int(runtime.get("patience", 3)),
    }
    systems = config.get("systems", [])
    is_bsm1 = system_id == "bsm1" or (system_id is None and list(systems) == ["bsm1"])
    if is_bsm1:
        from scs.systems.bsm1 import hydraulic_projection

        options["projection_factory"] = hydraulic_projection
    return options


def make_model_for_config(model_id: str, seed: int, config: dict[str, Any], system_id: str | None = None):
    runtime = config.get("model_runtime", {})
    budget = _learned_budget(config, system_id=system_id)
    if model_id == "hold_last":
        return HoldLastModel()
    if model_id == "linear_narx":
        return LinearNARXModel(
            random_state=seed,
            use_history=bool(runtime.get("use_history", False)),
            lag_steps=int(runtime.get("lag_steps", 1)),
        )
    if model_id == "mlp_state_space":
        return MLPStateSpaceModel(
            random_state=seed,
            hidden_layer_sizes=(32,),
            max_iter=int(runtime.get("mlp_max_iter", 80)),
        )
    if model_id == "ensemble_mlp":
        return EnsembleMLPModel(
            random_state=seed,
            n_members=int(runtime.get("ensemble_members", 2)),
            max_iter=int(runtime.get("ensemble_mlp_max_iter", 70)),
            seed_offset=int(runtime.get("ensemble_seed_offset", 0)),
        )
    if model_id == "gradient_boosted_narx":
        return GradientBoostedNARXModel(
            random_state=seed,
            max_iter=int(runtime.get("gradient_boosting_max_iter", 60)),
        )
    if model_id == "lstm_world":
        from scs.models.lstm_world import LSTMWorldModel

        return LSTMWorldModel(
            random_state=seed,
            hidden_dim=int(runtime.get("lstm_hidden", 64)),
            num_layers=int(runtime.get("lstm_layers", 2)),
            epochs=int(runtime.get("lstm_epochs", 30)),
            use_history=bool(runtime.get("use_history", False)),
            **budget,
        )
    if model_id == "ensemble_lstm":
        from scs.models.ensemble_lstm import EnsembleLSTMModel

        return EnsembleLSTMModel(
            random_state=seed,
            n_members=int(runtime.get("ensemble_members", 5)),
            hidden_dim=int(runtime.get("lstm_hidden", 64)),
            num_layers=int(runtime.get("lstm_layers", 2)),
            epochs=int(runtime.get("lstm_epochs", 30)),
            use_history=bool(runtime.get("use_history", False)),
            **budget,
        )
    if model_id == "recurrent_world":
        from scs.models.recurrent_world import RecurrentWorldModel

        return RecurrentWorldModel(
            random_state=seed,
            hidden_dim=int(runtime.get("rssm_hidden", 32)),
            latent_dim=int(runtime.get("rssm_latent", 8)),
            epochs=int(runtime.get("rssm_epochs", 20)),
            **budget,
        )
    if model_id == "res_mlp_world":
        from scs.models.res_mlp_world import ResMLPWorldModel

        return ResMLPWorldModel(
            random_state=seed,
            hidden_dim=int(runtime.get("res_mlp_hidden", 128)),
            num_blocks=int(runtime.get("res_mlp_blocks", 2)),
            epochs=int(runtime.get("res_mlp_epochs", runtime.get("lstm_epochs", 120))),
            state_noise_std=float(runtime.get("res_mlp_state_noise_std", 0.05)),
            use_history=bool(runtime.get("use_history", False)),
            lag_steps=int(runtime.get("lag_steps", 1)),
            **budget,
        )
    if model_id == "ensemble_res_mlp":
        from scs.models.ensemble_res_mlp import EnsembleResMLPModel

        return EnsembleResMLPModel(
            random_state=seed,
            n_members=int(runtime.get("ensemble_members", 5)),
            hidden_dim=int(runtime.get("res_mlp_hidden", 128)),
            num_blocks=int(runtime.get("res_mlp_blocks", 2)),
            epochs=int(runtime.get("res_mlp_epochs", runtime.get("lstm_epochs", 120))),
            state_noise_std=float(runtime.get("res_mlp_state_noise_std", 0.05)),
            use_history=bool(runtime.get("use_history", False)),
            lag_steps=int(runtime.get("lag_steps", 1)),
            **budget,
        )
    raise ValueError(f"unknown model_id: {model_id}")


def generate_ode_dataset(system_id: str, config: dict[str, Any], seed: int) -> dict[str, TrajectoryBatch]:
    data = config["data"]
    kwargs = {
        "n_model_train": int(data["n_model_train"]),
        "n_calibration_id": int(data["n_calibration_id"]),
        "n_calibration_ood": int(data["n_calibration_ood"]),
        "n_test_id": int(data["n_test_id"]),
        "n_test_ood": int(data["n_test_ood"]),
        "horizon": int(data["horizon"]),
        "dt": float(data["dt"]),
        "seed": int(seed),
    }
    if system_id == "two_tank":
        return generate_calibrated_two_tank_dataset(**kwargs)
    if system_id == "cstr":
        return generate_calibrated_cstr_dataset(**kwargs)
    if system_id == "heat_exchanger":
        return generate_calibrated_heat_exchanger_dataset(**kwargs)
    raise ValueError(f"unknown ODE system_id: {system_id}")


def load_event_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a mapping")
    for system_id, system_config in config.items():
        thresholds = system_config.get("thresholds", {})
        for key, value in thresholds.items():
            if isinstance(value, str):
                raise ValueError(f"placeholder event threshold for {system_id}.{key}: {value}")
            float(value)
    return config


def split_role(split: str) -> str:
    if split == "model_train":
        return "model_train"
    if split.startswith("judge_calibration"):
        return "judge_calibration"
    if split.startswith("judge_test"):
        return "judge_test"
    raise ValueError(f"unknown split role: {split}")


def _batch_hash(batch: TrajectoryBatch, index: int) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(batch.states[index]).tobytes())
    digest.update(np.ascontiguousarray(batch.actions[index]).tobytes())
    digest.update(np.ascontiguousarray(batch.disturbances[index]).tobytes())
    return digest.hexdigest()


def split_overlap_report(dataset: dict[str, TrajectoryBatch]) -> dict[str, Any]:
    calibration_hashes: set[str] = set()
    test_hashes: set[str] = set()
    for split, batch in dataset.items():
        hashes = {_batch_hash(batch, idx) for idx in range(batch.n_trajectories)}
        role = split_role(split)
        if role == "judge_calibration":
            calibration_hashes.update(hashes)
        elif role == "judge_test":
            test_hashes.update(hashes)
    overlap = sorted(calibration_hashes.intersection(test_hashes))
    return {
        "calibration_hash_count": len(calibration_hashes),
        "test_hash_count": len(test_hashes),
        "overlap_count": len(overlap),
        "overlap_examples": overlap[:5],
    }


def trajectory_event_flags(system_id: str, states: np.ndarray, event_config: dict[str, Any]) -> dict[str, bool]:
    thresholds = event_config[system_id]["thresholds"]
    states = np.asarray(states, dtype=float)
    if system_id == "two_tank":
        level_min = float(thresholds["level_min"])
        level_max = float(thresholds["level_max"])
        return {
            "overflow_event": bool(np.any(states > level_max)),
            "underflow_event": bool(np.any(states < level_min)),
        }
    if system_id == "cstr":
        temp_high = float(thresholds["temperature_high"])
        c_low = float(thresholds["concentration_low"])
        c_high = float(thresholds["concentration_high"])
        temperature_above = bool(np.any(states[:, 1] > temp_high))
        concentration_out = bool(np.any((states[:, 0] < c_low) | (states[:, 0] > c_high)))
        return {
            "temperature_above_limit": temperature_above,
            "concentration_out_of_safe_range": concentration_out,
            "unsafe_reactor_state": bool(temperature_above or concentration_out),
        }
    if system_id == "heat_exchanger":
        high = float(thresholds["outlet_temperature_high"])
        low = float(thresholds["outlet_temperature_low"])
        target = float(thresholds["target_outlet_temperature"])
        tracking = float(thresholds["tracking_error_high"])
        hot_out = states[:, 0]
        return {
            "outlet_temperature_above_limit": bool(np.any(hot_out > high)),
            "outlet_temperature_below_limit": bool(np.any(hot_out < low)),
            "large_temperature_tracking_error": bool(np.any(np.abs(hot_out - target) > tracking)),
        }
    if system_id == "bsm1":
        from scs.systems.bsm1 import effluent_limit_flags

        return effluent_limit_flags(states, thresholds)
    raise ValueError(f"unknown system_id for events: {system_id}")


def trajectory_bad_event(system_id: str, states: np.ndarray, event_config: dict[str, Any]) -> bool:
    return bool(any(trajectory_event_flags(system_id, states, event_config).values()))
