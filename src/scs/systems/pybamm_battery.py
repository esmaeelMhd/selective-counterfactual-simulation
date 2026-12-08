"""PyBaMM SPMe + lumped-thermal Li-ion battery fast-charging simulator (partially observed).

Simulates a Chen2020 LG M50 21700 NMC811/Graphite cell using ``pybamm.lithium_ion.SPMe``
with lumped thermal coupling and smooth multistage charging profiles solved by
``IDAKLUSolver`` (compiled once per worker via ``pybamm.InputParameter``).

Partial observability contract:
- Internal PDE state: radial & spatial lithium concentrations in negative/positive
  electrode particles and electrolyte, hidden initial state of charge ``SOC_0``, and
  unobserved cell contact resistance ``R_contact`` (aging).
- Observed sensor state ``states``: ``(N, T + 1, 3)`` —
  ``[Terminal voltage (V), Cell temperature (K), Anode surface potential at separator (V)]``.
- Controls ``actions``: ``(N, T, 1)`` — charging C-rate (positive = charge).
- Disturbances ``disturbances``: ``(N, T, 1)`` — ambient temperature ``(deg C)``.
- ``measured_history``: ``(N, H, 5)`` — pre-rollout 5-min pulse window
  ``[C_rate, T_amb_C, V, T, eta_sep]`` (``H = 10`` steps at ``dt = 30 s``).

Electrochemical safety limits (3-channel):
- ``over_voltage``: ``max_t V(t) > 4.20 V`` (upper limit, ``+1``)
- ``over_temp``: ``max_t T(t) > 313.15 K`` (40 deg C upper limit, ``+1``)
- ``lithium_plating``: ``min_t eta_sep(t) < 0.0 V`` vs. Li/Li+ (lower limit, ``-1``)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import numpy as np

from scs.data.schemas import load_dataset, save_dataset
from scs.parallel import resolve_workers
from scs.systems.base import TrajectoryBatch

DT_SECONDS = 30.0
HISTORY_STEPS = 10   # 5 minutes observed pre-conditioning pulse
HORIZON_STEPS = 30   # 15 minutes counterfactual multistage charging horizon
NOMINAL_CAPACITY_AH = 5.0
TRANSITION_WIDTH_S = 10.0

OVER_VOLTAGE_LIMIT_V = 4.20
OVER_TEMP_LIMIT_K = 313.15
PLATING_LIMIT_V = 0.0

SAFETY_CHANNEL_NAMES = ("over_voltage_4p20V", "over_temp_313K", "lithium_plating_0V")
SAFETY_LIMITS = np.array([OVER_VOLTAGE_LIMIT_V, OVER_TEMP_LIMIT_K, PLATING_LIMIT_V], dtype=float)
SAFETY_DIRECTIONS = np.array([1.0, 1.0, -1.0], dtype=float)
# Fixed physical channel scales [V, K, V] so label-free risk scores never divide by 0.0 V or 313 K.
SAFETY_CHANNEL_SCALES = np.array([0.50, 20.0, 0.05], dtype=float)

_V_VAR = "Terminal voltage [V]"
_T_VAR = "Volume-averaged cell temperature [K]"
_ETA_VAR = "Negative electrode surface potential difference at separator interface [V]"

_WORKER_SIM: Any = None


def _build_compiled_sim() -> Any:
    try:
        import pybamm
    except ImportError as exc:
        raise ImportError(
            "pybamm_battery requires optional dependency 'pybamm' (install with: pip install -e '.[battery]')"
        ) from exc

    pybamm.set_logging_level("ERROR")
    model = pybamm.lithium_ion.SPMe({"thermal": "lumped"})
    param = pybamm.ParameterValues("Chen2020")
    param["Upper voltage cut-off [V]"] = 6.0
    param["Lower voltage cut-off [V]"] = 1.5

    i0 = pybamm.InputParameter("I0")
    i1 = pybamm.InputParameter("I1")
    i2 = pybamm.InputParameter("I2")
    i3 = pybamm.InputParameter("I3")
    t_amb = pybamm.InputParameter("T_amb")
    r_contact = pybamm.InputParameter("R_contact")

    t = pybamm.t
    w = TRANSITION_WIDTH_S
    s1 = 0.5 * (1.0 + pybamm.tanh((t - 300.0) / w))
    s2 = 0.5 * (1.0 + pybamm.tanh((t - 600.0) / w))
    s3 = 0.5 * (1.0 + pybamm.tanh((t - 900.0) / w))
    # PyBaMM convention: negative current = charging.
    param["Current function [A]"] = -NOMINAL_CAPACITY_AH * (
        i0 + (i1 - i0) * s1 + (i2 - i1) * s2 + (i3 - i2) * s3
    )
    param["Ambient temperature [K]"] = t_amb
    param["Initial temperature [K]"] = t_amb
    param["Contact resistance [Ohm]"] = r_contact

    sim = pybamm.Simulation(model, parameter_values=param, solver=pybamm.IDAKLUSolver())
    # Warm compilation once with a nominal solve.
    t_eval = np.linspace(0.0, (HISTORY_STEPS + HORIZON_STEPS) * DT_SECONDS, HISTORY_STEPS + HORIZON_STEPS + 1)
    sim.solve(
        t_eval,
        initial_soc=0.25,
        inputs={"I0": 0.6, "I1": 1.0, "I2": 1.0, "I3": 0.8, "T_amb": 298.15, "R_contact": 0.005},
    )
    return sim


def _init_worker() -> None:
    global _WORKER_SIM
    _WORKER_SIM = _build_compiled_sim()


def _c_profile_eval(i0: float, i1: float, i2: float, i3: float, ts: np.ndarray) -> np.ndarray:
    w = TRANSITION_WIDTH_S
    z1 = 0.5 * (1.0 + np.tanh((ts - 300.0) / w))
    z2 = 0.5 * (1.0 + np.tanh((ts - 600.0) / w))
    z3 = 0.5 * (1.0 + np.tanh((ts - 900.0) / w))
    return i0 + (i1 - i0) * z1 + (i2 - i1) * z2 + (i3 - i2) * z3


def _solve_chunk(specs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve a chunk of episodes ``specs`` ``(K, 7)`` = ``[soc, I0, I1, I2, I3, T_amb_K, R_contact]``."""
    global _WORKER_SIM
    if _WORKER_SIM is None:
        _WORKER_SIM = _build_compiled_sim()
    sim = _WORKER_SIM

    n_total = HISTORY_STEPS + HORIZON_STEPS
    t_end = n_total * DT_SECONDS
    t_eval = np.linspace(0.0, t_end, n_total + 1)
    t_mid = 0.5 * (t_eval[:-1] + t_eval[1:])

    k_rows = int(specs.shape[0])
    states = np.empty((k_rows, HORIZON_STEPS + 1, 3), dtype=float)
    actions = np.empty((k_rows, HORIZON_STEPS, 1), dtype=float)
    dists = np.empty((k_rows, HORIZON_STEPS, 1), dtype=float)
    history = np.empty((k_rows, HISTORY_STEPS, 5), dtype=float)

    for idx in range(k_rows):
        soc, i0, i1, i2, i3, t_amb, r_c = [float(v) for v in specs[idx]]
        sol = sim.solve(
            t_eval,
            initial_soc=soc,
            inputs={"I0": i0, "I1": i1, "I2": i2, "I3": i3, "T_amb": t_amb, "R_contact": r_c},
        )
        if float(sol.t[-1]) < t_end - 1e-6:
            raise RuntimeError(
                f"PyBaMM SPMe truncated early at t={sol.t[-1]:.2f}s < {t_end:.1f}s "
                f"(soc={soc:.3f}, I={[i0, i1, i2, i3]}, T={t_amb:.1f}K, R={r_c:.4f})"
            )
        v_traj = np.asarray(sol[_V_VAR](t_eval), dtype=float)
        t_traj = np.asarray(sol[_T_VAR](t_eval), dtype=float)
        eta_traj = np.asarray(sol[_ETA_VAR](t_eval), dtype=float)
        y = np.stack([v_traj, t_traj, eta_traj], axis=-1)
        if not np.isfinite(y).all():
            raise RuntimeError("PyBaMM SPMe produced non-finite state values")

        c_step = _c_profile_eval(i0, i1, i2, i3, t_mid)
        t_amb_c = np.full(n_total, t_amb - 273.15, dtype=float)

        states[idx] = y[HISTORY_STEPS:]
        actions[idx, :, 0] = c_step[HISTORY_STEPS:]
        dists[idx, :, 0] = t_amb_c[HISTORY_STEPS:]
        history[idx, :, 0] = c_step[:HISTORY_STEPS]
        history[idx, :, 1] = t_amb_c[:HISTORY_STEPS]
        history[idx, :, 2:] = y[:HISTORY_STEPS]
    return states, actions, dists, history


def pybamm_safety_extrema(states: np.ndarray) -> np.ndarray:
    """Extract 3-channel safety extrema ``(..., T, 3) -> (..., 3)`` = ``[max_V, max_T, min_eta]``."""
    vals = np.asarray(states, dtype=float)
    if vals.ndim < 2 or vals.shape[-1] != 3:
        raise ValueError(f"pybamm_battery states must end with shape (time, 3), got {vals.shape}")
    return np.stack(
        [
            np.max(vals[..., 0], axis=-1),
            np.max(vals[..., 1], axis=-1),
            np.min(vals[..., 2], axis=-1),
        ],
        axis=-1,
    )


def pybamm_bad_event(
    true_extrema: np.ndarray,
    pred_extrema: np.ndarray,
    finite_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-episode mismatch on over-voltage (>4.20V), over-temp (>313.15K), or Li plating (<0V)."""
    t_ex = np.asarray(true_extrema, dtype=float)
    p_ex = np.asarray(pred_extrema, dtype=float)
    t_flags = SAFETY_DIRECTIONS[None, :] * (t_ex - SAFETY_LIMITS[None, :]) > 0.0
    p_flags = SAFETY_DIRECTIONS[None, :] * (p_ex - SAFETY_LIMITS[None, :]) > 0.0
    mismatch = np.any(t_flags != p_flags, axis=-1)
    if finite_mask is not None:
        mismatch = mismatch | (~np.asarray(finite_mask, dtype=bool))
    return mismatch


def pybamm_exogenous_covariates(actions: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
    """Observable exogenous covariates ``(N, 6)`` from charging C-rate schedule and ambient temp."""
    act = np.asarray(actions, dtype=float)[..., 0]  # (N, 30)
    t_amb_c = np.asarray(disturbances, dtype=float)[:, 0, 0]  # (N,)
    return np.column_stack(
        [
            act.mean(axis=1),
            act.max(axis=1),
            act.std(axis=1),
            act[:, :10].mean(axis=1),
            act[:, 20:].mean(axis=1),
            t_amb_c,
        ]
    )


def _sample_split_specs(
    n_episodes: int,
    *,
    soc_range: tuple[float, float],
    i0_range: tuple[float, float],
    stage_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    t_amb_range: tuple[float, float],
    r_contact_range: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    specs = np.empty((n_episodes, 7), dtype=float)
    specs[:, 0] = rng.uniform(*soc_range, size=n_episodes)
    specs[:, 1] = rng.uniform(*i0_range, size=n_episodes)
    specs[:, 2] = rng.uniform(*stage_ranges[0], size=n_episodes)
    specs[:, 3] = rng.uniform(*stage_ranges[1], size=n_episodes)
    specs[:, 4] = rng.uniform(*stage_ranges[2], size=n_episodes)
    specs[:, 5] = rng.uniform(*t_amb_range, size=n_episodes)
    specs[:, 6] = rng.uniform(*r_contact_range, size=n_episodes)
    return specs


def _solve_all_specs(specs: np.ndarray, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(specs.shape[0])
    eff = resolve_workers(workers)
    if eff <= 1 or n < 16:
        return _solve_chunk(specs)
    n_chunks = min(eff * 2, n)
    chunks = [c for c in np.array_split(specs, n_chunks) if len(c) > 0]
    with ProcessPoolExecutor(max_workers=min(eff, len(chunks)), initializer=_init_worker) as pool:
        results = list(pool.map(_solve_chunk, chunks))
    return (
        np.concatenate([r[0] for r in results], axis=0),
        np.concatenate([r[1] for r in results], axis=0),
        np.concatenate([r[2] for r in results], axis=0),
        np.concatenate([r[3] for r in results], axis=0),
    )


def generate_pybamm_battery_dataset(
    seed: int = 0,
    *,
    n_train: int = 300,
    n_cal_id: int = 120,
    n_cal_control: int = 120,
    n_test_per_split: int = 300,
    workers: int = 0,
    cache_dir: str | Path | None = None,
) -> dict[str, TrajectoryBatch]:
    """Generate (or load cached) independent partially-observed PyBaMM SPMe splits for ``seed``."""
    expected_meta = {
        "system": "pybamm_spme_v1",
        "seed": int(seed),
        "n_train": int(n_train),
        "n_cal_id": int(n_cal_id),
        "n_cal_control": int(n_cal_control),
        "n_test_per_split": int(n_test_per_split),
        "history_steps": HISTORY_STEPS,
        "horizon_steps": HORIZON_STEPS,
        "dt_seconds": DT_SECONDS,
    }
    seed_dir = Path(cache_dir) / f"seed_{int(seed)}" if cache_dir is not None else None
    if seed_dir is not None and (seed_dir / "cache_meta.json").is_file():
        saved = json.loads((seed_dir / "cache_meta.json").read_text(encoding="utf-8"))
        if saved.get("params") == expected_meta and all((seed_dir / f"{s}.npz").is_file() for s in saved.get("splits", [])):
            return load_dataset(seed_dir)

    rng = np.random.default_rng(40_000 + int(seed) * 1009)
    split_defs = [
        (
            "model_train",
            "nominal_charge",
            n_train,
            dict(
                soc_range=(0.12, 0.38),
                i0_range=(0.30, 1.00),
                stage_ranges=((0.40, 1.45), (0.40, 1.45), (0.40, 1.45)),
                t_amb_range=(291.15, 305.15),
                r_contact_range=(0.000, 0.010),
            ),
        ),
        (
            "judge_calibration_id",
            "nominal_charge",
            n_cal_id,
            dict(
                soc_range=(0.12, 0.38),
                i0_range=(0.30, 1.00),
                stage_ranges=((0.40, 1.45), (0.40, 1.45), (0.40, 1.45)),
                t_amb_range=(291.15, 305.15),
                r_contact_range=(0.000, 0.010),
            ),
        ),
        (
            "judge_calibration_control",
            "moderate_fast_charge",
            n_cal_control,
            dict(
                soc_range=(0.12, 0.36),
                i0_range=(0.30, 1.00),
                stage_ranges=((1.15, 1.65), (1.00, 1.60), (0.80, 1.50)),
                t_amb_range=(291.15, 305.15),
                r_contact_range=(0.000, 0.010),
            ),
        ),
        (
            "judge_test_id_holdout",
            "nominal_holdout",
            n_test_per_split,
            dict(
                soc_range=(0.12, 0.38),
                i0_range=(0.30, 1.00),
                stage_ranges=((0.40, 1.45), (0.40, 1.45), (0.40, 1.45)),
                t_amb_range=(291.15, 305.15),
                r_contact_range=(0.000, 0.010),
            ),
        ),
        (
            "judge_test_fast_charge",
            "counterfactual_fast_charge",
            n_test_per_split,
            dict(
                soc_range=(0.10, 0.34),
                i0_range=(0.30, 1.00),
                stage_ranges=((1.45, 2.05), (1.10, 1.95), (0.65, 1.75)),
                t_amb_range=(291.15, 305.15),
                r_contact_range=(0.000, 0.010),
            ),
        ),
        (
            "judge_test_cold_aged",
            "cold_ambient_aged_cell",
            n_test_per_split,
            dict(
                soc_range=(0.12, 0.38),
                i0_range=(0.30, 1.00),
                stage_ranges=((0.40, 1.45), (0.40, 1.45), (0.40, 1.45)),
                t_amb_range=(275.15, 286.15),
                r_contact_range=(0.018, 0.045),
            ),
        ),
        (
            "judge_test_cold_fast_charge",
            "cold_aged_fast_charge",
            n_test_per_split,
            dict(
                soc_range=(0.10, 0.34),
                i0_range=(0.30, 1.00),
                stage_ranges=((1.30, 1.95), (0.95, 1.75), (0.60, 1.55)),
                t_amb_range=(275.15, 286.15),
                r_contact_range=(0.018, 0.045),
            ),
        ),
    ]

    # Sample all split specs deterministically first, then solve all episodes in one worker pool pass.
    sampled: list[tuple[str, str, int, np.ndarray]] = []
    for split_name, scen, count, kwargs in split_defs:
        sampled.append((split_name, scen, count, _sample_split_specs(count, rng=rng, **kwargs)))

    all_specs = np.concatenate([item[3] for item in sampled], axis=0)
    all_states, all_actions, all_dists, all_hist = _solve_all_specs(all_specs, workers=workers)

    dataset: dict[str, TrajectoryBatch] = {}
    offset = 0
    for split_name, scen, count, _ in sampled:
        sl = slice(offset, offset + count)
        offset += count
        dataset[split_name] = TrajectoryBatch(
            states=all_states[sl],
            actions=all_actions[sl],
            disturbances=all_dists[sl],
            scenario_type=[scen] * count,
            split=split_name,
            system_id="pybamm_battery",
            measured_history=all_hist[sl],
        )

    if seed_dir is not None:
        save_dataset(dataset, seed_dir)
        (seed_dir / "cache_meta.json").write_text(
            json.dumps({"params": expected_meta, "splits": sorted(dataset)}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return dataset
