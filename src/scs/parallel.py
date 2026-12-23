"""Deterministic CPU multiprocessing helpers."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from scs.data.schemas import load_batch


def resolve_workers(workers: int | None) -> int:
    """Resolve a worker count where ``None`` or ``0`` means all available CPU cores."""
    if isinstance(workers, bool):
        raise ValueError("workers must be a non-negative integer, not a boolean")
    if workers is None or int(workers) == 0:
        return max(1, os.cpu_count() or 1)
    value = int(workers)
    if value < 0:
        raise ValueError(f"workers must be >= 0, got {value}")
    return value


def configure_worker_threads(*, configure_torch: bool = False) -> None:
    """Pin BLAS/OpenMP (and optionally PyTorch) intra-op threads to 1 inside worker processes."""
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    if not configure_torch:
        return
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


_FIT_TRAIN_CACHE: tuple[str, Any] | None = None


def _init_fit_worker() -> None:
    global _FIT_TRAIN_CACHE
    configure_worker_threads(configure_torch=True)
    _FIT_TRAIN_CACHE = None


def _fit_model_task(
    task: tuple[int, str, int | None, Any, str],
) -> tuple[int, str, int | None, Any]:
    global _FIT_TRAIN_CACHE
    seed_int, model_id, member_idx, estimator, train_path = task
    if _FIT_TRAIN_CACHE is None or _FIT_TRAIN_CACHE[0] != train_path:
        _FIT_TRAIN_CACHE = (train_path, load_batch(train_path))
    estimator.fit(_FIT_TRAIN_CACHE[1])
    return seed_int, model_id, member_idx, estimator


def _model_fit_priority(model_id: str) -> int:
    if model_id == "recurrent_world":
        return 0
    if model_id in {"ensemble_lstm", "lstm_world"}:
        return 1
    if model_id in {"gradient_boosted_narx", "ensemble_mlp", "mlp_state_space"}:
        return 2
    return 3


def _finalize_ensemble_model(model: Any, state_dim: int) -> None:
    members = getattr(model, "members", None)
    if members and hasattr(model, "residual_std"):
        stds = [member.residual_std for member in members if getattr(member, "residual_std", None) is not None]
        model.residual_std = np.mean(np.vstack(stds), axis=0) if stds else np.full(state_dim, 1e-5)


def fit_models_across_seeds_parallel(
    stage: str,
    system_id: str,
    models_by_seed: dict[int, dict[str, Any]],
    train_paths: dict[int, str],
    state_dims: dict[int, int],
    workers: int,
) -> None:
    tasks: list[tuple[int, int, str, int | None, Any, str]] = []
    for seed_int, models in models_by_seed.items():
        train_path = train_paths[seed_int]
        for model_id, model in models.items():
            priority = _model_fit_priority(model_id)
            members = getattr(model, "members", None)
            if isinstance(members, list) and members:
                for member_idx, member in enumerate(members):
                    tasks.append((priority, seed_int, model_id, member_idx, member, train_path))
            else:
                tasks.append((priority, seed_int, model_id, None, model, train_path))
    if not tasks:
        return
    # Longest-processing-time first so long RSSM/LSTM fits start immediately across all cores.
    tasks.sort(key=lambda item: (item[0], item[1], item[2], -1 if item[3] is None else item[3]))
    payloads = [(seed_int, model_id, member_idx, estimator, train_path) for _, seed_int, model_id, member_idx, estimator, train_path in tasks]
    n_procs = min(workers, len(payloads))
    completed = 0
    total = len(payloads)
    with ProcessPoolExecutor(max_workers=n_procs, initializer=_init_fit_worker) as pool:
        futures = [pool.submit(_fit_model_task, payload) for payload in payloads]
        for future in as_completed(futures):
            seed_int, model_id, member_idx, fitted = future.result()
            if member_idx is None:
                models_by_seed[seed_int][model_id] = fitted
                label = model_id
            else:
                models_by_seed[seed_int][model_id].members[member_idx] = fitted
                label = f"{model_id}[{member_idx}]"
            completed += 1
            print(f"stage {stage} {system_id} fitted {completed}/{total}: seed {seed_int} {label}", flush=True)
    for seed_int, models in models_by_seed.items():
        for model in models.values():
            _finalize_ensemble_model(model, state_dims[seed_int])
