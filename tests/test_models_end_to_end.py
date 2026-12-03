from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from examples.custom_model_example import DampedLinearUserModel, run_example
from scs.data.generate import generate_dataset
from scs.experiments.registry import make_model
from scs.metrics.trajectory import rmse
from scs.models.mlp_state_space import MLPStateSpaceModel


def test_required_models_train_and_predict() -> None:
    dataset = generate_dataset("two_tank", 90, 16, 8, horizon=25, dt=0.1, seed=9)
    train = dataset["train"]
    test = dataset["id_test"]
    model_ids = ["hold_last", "linear_narx", "mlp_state_space"]
    errors = {}
    for idx, model_id in enumerate(model_ids):
        model = make_model(model_id, seed=idx)
        model.fit(train)
        pred = model.predict_rollout(test.states[0, 0], test.actions[0], test.disturbances[0])
        assert pred.shape == test.states[0].shape
        assert np.isfinite(pred).all()
        assert not np.allclose(pred, 0.0)
        samples = model.predict_rollout_samples(test.states[0, 0], test.actions[0], test.disturbances[0], n_samples=3)
        assert samples.shape == (3, test.horizon + 1, train.states.shape[-1])
        assert np.isfinite(samples).all()

        split_errors = []
        for i in range(test.n_trajectories):
            pred_i = model.predict_rollout(test.states[i, 0], test.actions[i], test.disturbances[i])
            split_errors.append(rmse(pred_i, test.states[i]))
        errors[model_id] = float(np.mean(split_errors))

    assert errors["linear_narx"] < errors["hold_last"]


def test_mlp_state_space_small_batch_fit_emits_no_batch_size_warning() -> None:
    dataset = generate_dataset("two_tank", 6, 4, 4, horizon=8, dt=0.1, seed=3)
    train = dataset["train"]
    test = dataset["id_test"]
    model = MLPStateSpaceModel(random_state=0, max_iter=20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train)
    batch_warnings = [w for w in caught if "batch_size" in str(w.message)]
    assert batch_warnings == []
    pred = model.predict_rollout(test.states[0, 0], test.actions[0], test.disturbances[0])
    assert pred.shape == test.states[0].shape
    assert np.isfinite(pred).all()


def test_custom_model_example_accepts_history_and_scores_refusal(tmp_path: Path) -> None:
    dataset = generate_dataset("two_tank", 16, 4, 4, horizon=10, dt=0.1, seed=5)
    model = DampedLinearUserModel()
    model.fit(dataset["train"])
    test = dataset["id_test"]
    pred = model.predict_rollout(test.states[0, 0], test.actions[0], test.disturbances[0], history=None)
    assert pred.shape == test.states[0].shape

    summary = run_example(tmp_path)
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved == summary
    assert np.isfinite(summary["rmse_mean"])
    assert 0.0 <= summary["support_far_at_10"] <= 1.0
    assert 0.0 <= summary["random_far_at_10"] <= 1.0
    assert summary["bad_threshold"] > 0.0

