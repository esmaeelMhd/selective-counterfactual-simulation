"""FDA-accepted UVa/Padova 2008 Type 1 Diabetes simulator (partially observed CGM track).

Implements the exact 13-state physiological ODE of Dalla Man et al. (2007) / Magni et al.
(2007) with the MIT-licensed 30-patient virtual cohort from ``jxx123/simglucose``
(``data/uva_padova_patients.csv`` and ``data/uva_padova_quest.csv``), vectorized in pure
NumPy without legacy ``gym==0.9.4`` or ``pkg_resources`` dependencies.

Partial observability contract:
- Internal physiological state: ``13`` compartments (stomach solid/liquid, gut, plasma &
  tissue glucose, plasma/liver/subcutaneous insulin, insulin actions, subcutaneous glucose).
- Observed sensor state ``states``: ``(N, T + 1, 1)`` — subcutaneous CGM glucose ``Gsub``
  (mg/dL) only (12 of 13 compartments are hidden from simulators and judges).
- Controls ``actions``: ``(N, T, 1)`` — weight-normalized insulin delivery ``(mU/kg/min)``.
- Disturbances ``disturbances``: ``(N, T, 4)`` — ``[cho_mg_kg_min, basal_mU_kg_min, 10/CR, CF/100]``
  (meal carbohydrate ingestion plus the patient's pump-programmed clinical basal rate,
  carb-to-insulin ratio, and correction factor known to any AID bolus calculator).
- ``measured_history``: ``(N, H, 6)`` — pre-rollout ``[action, disturbances(4), Gsub]`` window
  (default ``H = 12`` steps = 60 min at 5-min CGM sampling) after varied pre-history meal
  and bolus activity so hidden states are non-trivial at ``t = 0``.

Operational safety limits (clinical ADA/consensus thresholds, 2-channel):
- ``hypoglycemia``: ``min_t BG(t) < 70.0 mg/dL`` (lower limit)
- ``hyperglycemia``: ``max_t BG(t) > 180.0 mg/dL`` (upper limit)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scs.data.schemas import load_dataset, save_dataset
from scs.systems.base import TrajectoryBatch

_DATA_DIR = Path(__file__).resolve().parent / "data"
PATIENTS_CSV = _DATA_DIR / "uva_padova_patients.csv"
QUEST_CSV = _DATA_DIR / "uva_padova_quest.csv"

CGM_STEP_MINUTES = 5
HISTORY_STEPS = 12   # 60 minutes of observed CGM/insulin/CHO history
HORIZON_STEPS = 72   # 6 hours counterfactual rollout
PRE_WARMUP_STEPS = 24  # 2 hours varied pre-history before the 60-min observed history window
RK4_SUBSTEPS_PER_MIN = 4
EAT_RATE_G_PER_MIN = 5.0

HYPO_LIMIT_MG_DL = 70.0
HYPER_LIMIT_MG_DL = 180.0
SAFETY_CHANNEL_NAMES = ("hypo_below_70", "hyper_above_180")
SAFETY_LIMITS = np.array([HYPO_LIMIT_MG_DL, HYPER_LIMIT_MG_DL], dtype=float)
# Directions: -1 means violation when min_t y < limit; +1 means violation when max_t y > limit.
SAFETY_DIRECTIONS = np.array([-1.0, 1.0], dtype=float)
SAFETY_CHANNEL_SCALES = np.array([HYPO_LIMIT_MG_DL, HYPER_LIMIT_MG_DL], dtype=float)

# Disjoint virtual patient cohorts (zero patient overlap between nominal and shifted test patients).
TRAIN_PATIENTS = (
    "adult#001", "adult#002", "adult#003", "adult#004", "adult#005", "adult#006",
    "adolescent#001", "adolescent#002", "adolescent#003", "adolescent#004", "adolescent#005", "adolescent#006",
)
HELD_OUT_PATIENTS = (
    "adult#007", "adult#008", "adult#009", "adult#010",
    "adolescent#007", "adolescent#008", "adolescent#009", "adolescent#010",
    "child#001", "child#002", "child#003", "child#004",
)


def load_patient_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    params = pd.read_csv(PATIENTS_CSV)
    quest = pd.read_csv(QUEST_CSV)
    return params, quest


def _param_dict(params_df: pd.DataFrame, names: list[str]) -> dict[str, np.ndarray]:
    indexed = params_df.set_index("Name").loc[names]
    keys = (
        "BW", "Ib", "kabs", "kmax", "kmin", "b", "d", "Vg", "Vi", "Vm0", "Vmx", "Km0",
        "k2", "k1", "p2u", "m1", "m2", "m4", "m30", "ki", "kp1", "kp2", "kp3",
        "f", "ke1", "ke2", "Fsnc", "kd", "ksc", "ka1", "ka2", "u2ss",
    )
    out = {k: indexed[k].to_numpy(dtype=float) for k in keys}
    x0_cols = [f"x0_{i:2d}" for i in range(1, 14)]
    out["x0"] = indexed[x0_cols].to_numpy(dtype=float)
    return out


def uva_padova_rhs(
    x: np.ndarray,
    cho_g_per_min: np.ndarray,
    insulin_u_per_min: np.ndarray,
    p: dict[str, np.ndarray],
    last_qsto: np.ndarray,
    last_foodtaken_g: np.ndarray,
) -> np.ndarray:
    """Vectorized 13-state UVa/Padova 2008 ODE RHS matching ``simglucose.patient.t1dpatient.T1DPatient.model``.

    Shapes: ``x`` ``(N, 13)``, ``cho_g_per_min`` ``(N,)``, ``insulin_u_per_min`` ``(N,)`` -> ``(N, 13)``.
    """
    dxdt = np.zeros_like(x, dtype=float)
    d_mg = cho_g_per_min * 1000.0
    ins_pmol = insulin_u_per_min * 6000.0 / p["BW"]

    qsto = x[:, 0] + x[:, 1]
    dbar = last_qsto + last_foodtaken_g * 1000.0

    dxdt[:, 0] = -p["kmax"] * x[:, 0] + d_mg

    kgut = np.full(len(x), 0.0, dtype=float)
    pos = dbar > 0.0
    if np.any(pos):
        aa = 5.0 / (2.0 * dbar[pos] * (1.0 - p["b"][pos]))
        cc = 5.0 / (2.0 * dbar[pos] * p["d"][pos])
        kgut[pos] = p["kmin"][pos] + 0.5 * (p["kmax"][pos] - p["kmin"][pos]) * (
            np.tanh(aa * (qsto[pos] - p["b"][pos] * dbar[pos]))
            - np.tanh(cc * (qsto[pos] - p["d"][pos] * dbar[pos]))
            + 2.0
        )
    kgut[~pos] = p["kmax"][~pos]

    dxdt[:, 1] = p["kmax"] * x[:, 0] - x[:, 1] * kgut
    dxdt[:, 2] = kgut * x[:, 1] - p["kabs"] * x[:, 2]

    rat = p["f"] * p["kabs"] * x[:, 2] / p["BW"]
    egp = np.maximum(p["kp1"] - p["kp2"] * x[:, 3] - p["kp3"] * x[:, 8], 0.0)
    et = np.where(x[:, 3] > p["ke2"], p["ke1"] * (x[:, 3] - p["ke2"]), 0.0)

    dxdt[:, 3] = (x[:, 3] >= 0.0) * (egp + rat - p["Fsnc"] - et - p["k1"] * x[:, 3] + p["k2"] * x[:, 4])

    vmt = p["Vm0"] if "Vm0" in p else None
    if vmt is None:
        raise RuntimeError("missing Vm0 parameter")
    vmt = p["Vm0"] + p["Vmx"] * x[:, 6]
    uid = vmt * x[:, 4] / (p["Km0"] + x[:, 4])
    dxdt[:, 4] = (x[:, 4] >= 0.0) * (-uid + p["k1"] * x[:, 3] - p["k2"] * x[:, 4])

    dxdt[:, 5] = (x[:, 5] >= 0.0) * (
        -(p["m2"] + p["m4"]) * x[:, 5] + p["m1"] * x[:, 9] + p["ka1"] * x[:, 10] + p["ka2"] * x[:, 11]
    )
    i_t = x[:, 5] / p["Vi"]
    dxdt[:, 6] = -p["p2u"] * x[:, 6] + p["p2u"] * (i_t - p["Ib"])
    dxdt[:, 7] = -p["ki"] * (x[:, 7] - i_t)
    dxdt[:, 8] = -p["ki"] * (x[:, 8] - x[:, 7])
    dxdt[:, 9] = (x[:, 9] >= 0.0) * (-(p["m1"] + p["m30"]) * x[:, 9] + p["m2"] * x[:, 5])
    dxdt[:, 10] = (x[:, 10] >= 0.0) * (ins_pmol - (p["ka1"] + p["kd"]) * x[:, 10])
    dxdt[:, 11] = (x[:, 11] >= 0.0) * (p["kd"] * x[:, 10] - p["ka2"] * x[:, 11])
    dxdt[:, 12] = (x[:, 12] >= 0.0) * (-p["ksc"] * x[:, 12] + p["ksc"] * x[:, 3])
    return dxdt


def simulate_uva_padova_batch(
    patient_names: list[str],
    cho_announced_g: np.ndarray,
    insulin_u_per_min: np.ndarray,
    init_states: np.ndarray | None = None,
    substeps_per_min: int = RK4_SUBSTEPS_PER_MIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 1-minute UVa/Padova ODE rollout over ``N`` independent episodes.

    Inputs:
    - ``cho_announced_g``: ``(N, M)`` announced meal carbs (g) at each 1-min tick
    - ``insulin_u_per_min``: ``(N, M)`` insulin delivery rate (U/min) at each 1-min tick
    Returns ``(bg_mg_dl, full_states)`` with shapes ``(N, M + 1)`` and ``(N, M + 1, 13)``.
    """
    params_df, _ = load_patient_tables()
    p = _param_dict(params_df, patient_names)

    n, n_min = cho_announced_g.shape
    x = p["x0"].copy() if init_states is None else np.asarray(init_states, dtype=float).copy()
    states = np.empty((n, n_min + 1, 13), dtype=float)
    states[:, 0, :] = x

    planned_meal = np.zeros(n, dtype=float)
    is_eating = np.zeros(n, dtype=bool)
    last_cho = np.zeros(n, dtype=float)
    last_qsto = x[:, 0] + x[:, 1]
    last_foodtaken = np.zeros(n, dtype=float)

    dt = 1.0 / float(substeps_per_min)
    for t in range(n_min):
        planned_meal += cho_announced_g[:, t]
        to_eat = np.where(planned_meal > 0.0, np.minimum(EAT_RATE_G_PER_MIN, planned_meal), 0.0)
        planned_meal = np.maximum(planned_meal - to_eat, 0.0)

        started = (to_eat > 0.0) & (last_cho <= 0.0)
        if np.any(started):
            last_qsto[started] = x[started, 0] + x[started, 1]
            last_foodtaken[started] = 0.0
            is_eating[started] = True
        last_foodtaken = np.where(is_eating, last_foodtaken + to_eat, last_foodtaken)
        finished = (to_eat <= 0.0) & (last_cho > 0.0)
        is_eating[finished] = False
        last_cho = to_eat

        ins = insulin_u_per_min[:, t]
        for _ in range(substeps_per_min):
            k1 = uva_padova_rhs(x, to_eat, ins, p, last_qsto, last_foodtaken)
            k2 = uva_padova_rhs(x + 0.5 * dt * k1, to_eat, ins, p, last_qsto, last_foodtaken)
            k3 = uva_padova_rhs(x + 0.5 * dt * k2, to_eat, ins, p, last_qsto, last_foodtaken)
            k4 = uva_padova_rhs(x + dt * k3, to_eat, ins, p, last_qsto, last_foodtaken)
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states[:, t + 1, :] = x

    bg = states[:, :, 12] / p["Vg"][:, None]
    return bg, states


def uva_padova_safety_extrema(states: np.ndarray) -> np.ndarray:
    """Extract 2-channel safety extrema ``(..., T, 1) -> (..., 2)`` = ``[min_BG, max_BG]``."""
    vals = np.asarray(states, dtype=float)
    if vals.ndim < 2 or vals.shape[-1] != 1:
        raise ValueError(f"uva_padova states must end with shape (time, 1), got {vals.shape}")
    bg = vals[..., 0]
    return np.stack([np.min(bg, axis=-1), np.max(bg, axis=-1)], axis=-1)


def uva_padova_bad_event(
    true_extrema: np.ndarray,
    pred_extrema: np.ndarray,
    finite_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-episode mismatch on hypoglycemia (<70) or hyperglycemia (>180); non-finite is bad."""
    t_ex = np.asarray(true_extrema, dtype=float)
    p_ex = np.asarray(pred_extrema, dtype=float)
    t_flags = np.stack([t_ex[..., 0] < HYPO_LIMIT_MG_DL, t_ex[..., 1] > HYPER_LIMIT_MG_DL], axis=-1)
    p_flags = np.stack([p_ex[..., 0] < HYPO_LIMIT_MG_DL, p_ex[..., 1] > HYPER_LIMIT_MG_DL], axis=-1)
    mismatch = np.any(t_flags != p_flags, axis=-1)
    if finite_mask is not None:
        mismatch = mismatch | (~np.asarray(finite_mask, dtype=bool))
    return mismatch


def uva_padova_exogenous_covariates(actions: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
    """Observable exogenous covariates ``(N, 9)`` from insulin actions, carbs, and pump settings."""
    act = np.asarray(actions, dtype=float)[..., 0]
    dist = np.asarray(disturbances, dtype=float)
    cho = dist[..., 0]
    cols = [
        act.mean(axis=1),
        act.max(axis=1),
        act.std(axis=1),
        cho.mean(axis=1),
        cho.max(axis=1),
        (cho > 0.0).sum(axis=1).astype(float),
    ]
    if dist.shape[-1] >= 4:
        cols.extend([dist[:, 0, 1], dist[:, 0, 2], dist[:, 0, 3]])
    return np.column_stack(cols)


def _generate_split(
    *,
    split: str,
    scenario_type: str,
    n_episodes: int,
    patient_pool: tuple[str, ...],
    bolus_scale_ranges: list[tuple[float, float]],
    meal_grams_range: tuple[float, float],
    rng: np.random.Generator,
    history_steps: int = HISTORY_STEPS,
    horizon_steps: int = HORIZON_STEPS,
) -> TrajectoryBatch:
    params_df, quest_df = load_patient_tables()
    p_idx = params_df.set_index("Name")
    q_idx = quest_df.set_index("Name")

    chosen = [patient_pool[int(i)] for i in rng.integers(0, len(patient_pool), size=n_episodes)]
    bw = p_idx.loc[chosen, "BW"].to_numpy(dtype=float)
    u2ss = p_idx.loc[chosen, "u2ss"].to_numpy(dtype=float)
    cr = q_idx.loc[chosen, "CR"].to_numpy(dtype=float)
    cf = q_idx.loc[chosen, "CF"].to_numpy(dtype=float)
    basal_u_per_min = u2ss * bw / 6000.0
    basal_mU_kg_min = u2ss / 6.0

    total_steps = PRE_WARMUP_STEPS + history_steps + horizon_steps
    total_min = total_steps * CGM_STEP_MINUTES
    cho_min = np.zeros((n_episodes, total_min), dtype=float)
    ins_min = np.repeat(basal_u_per_min[:, None], total_min, axis=1)

    # Randomized pre-history snack + bolus during warmup/history so hidden insulin/gut states vary at t=0.
    t0_min = (PRE_WARMUP_STEPS + history_steps) * CGM_STEP_MINUTES
    for i in range(n_episodes):
        if rng.random() < 0.85:
            pre_t = int(rng.integers(15, t0_min - 15))
            pre_carbs = float(rng.uniform(15.0, 45.0))
            pre_bolus_u = (pre_carbs / cr[i]) * float(rng.uniform(0.85, 1.15))
            cho_min[i, pre_t] += pre_carbs
            ins_min[i, pre_t : min(pre_t + CGM_STEP_MINUTES, total_min)] += pre_bolus_u / CGM_STEP_MINUTES

        # Primary counterfactual horizon meal + bolus (and optional secondary snack).
        m1_t = t0_min + int(rng.integers(10, 90))
        m1_carbs = float(rng.uniform(*meal_grams_range))
        lo_b, hi_b = bolus_scale_ranges[int(rng.integers(0, len(bolus_scale_ranges)))]
        b_scale = float(rng.uniform(lo_b, hi_b))
        # Optional basal shift correlated with counterfactual dosing regime.
        if hi_b <= 0.75 or lo_b >= 1.25:
            basal_mult = float(rng.uniform(0.85, 1.15))
            ins_min[i, t0_min:] *= basal_mult
        m1_bolus_u = (m1_carbs / cr[i]) * b_scale
        cho_min[i, m1_t] += m1_carbs
        ins_min[i, m1_t : min(m1_t + CGM_STEP_MINUTES, total_min)] += m1_bolus_u / CGM_STEP_MINUTES

        if rng.random() < 0.45:
            m2_t = t0_min + int(rng.integers(150, 240))
            m2_carbs = float(rng.uniform(0.5 * meal_grams_range[0], 0.75 * meal_grams_range[1]))
            lo_b2, hi_b2 = bolus_scale_ranges[int(rng.integers(0, len(bolus_scale_ranges)))]
            m2_bolus_u = (m2_carbs / cr[i]) * float(rng.uniform(lo_b2, hi_b2))
            cho_min[i, m2_t] += m2_carbs
            ins_min[i, m2_t : min(m2_t + CGM_STEP_MINUTES, total_min)] += m2_bolus_u / CGM_STEP_MINUTES

    # Mild initial-state glucose jitter around fasting steady state.
    x0_cols = [f"x0_{i:2d}" for i in range(1, 14)]
    init_states = p_idx.loc[chosen, x0_cols].to_numpy(dtype=float).copy()
    bg_jitter = rng.uniform(0.85, 1.15, size=n_episodes)
    init_states[:, 3] *= bg_jitter
    init_states[:, 4] *= bg_jitter
    init_states[:, 12] *= bg_jitter

    bg_min, _ = simulate_uva_padova_batch(chosen, cho_min, ins_min, init_states=init_states)

    # Downsample to 5-minute CGM intervals; aggregate 5-min mean insulin (mU/kg/min) and CHO (mg/kg/min).
    bg_5m = bg_min[:, ::CGM_STEP_MINUTES]  # (N, total_steps + 1)
    ins_5m = ins_min.reshape(n_episodes, total_steps, CGM_STEP_MINUTES).mean(axis=2) * (1000.0 / bw[:, None])
    cho_5m = cho_min.reshape(n_episodes, total_steps, CGM_STEP_MINUTES).mean(axis=2) * (1000.0 / bw[:, None])
    basal_b = np.repeat(basal_mU_kg_min[:, None], total_steps, axis=1)
    inv_cr_b = np.repeat((10.0 / cr)[:, None], total_steps, axis=1)
    cf_b = np.repeat((cf / 100.0)[:, None], total_steps, axis=1)
    dist_5m = np.stack([cho_5m, basal_b, inv_cr_b, cf_b], axis=-1)

    h0 = PRE_WARMUP_STEPS
    t0 = PRE_WARMUP_STEPS + history_steps
    hist_actions = ins_5m[:, h0:t0, None]
    hist_dist = dist_5m[:, h0:t0, :]
    hist_states = bg_5m[:, h0:t0, None]
    measured_history = np.concatenate([hist_actions, hist_dist, hist_states], axis=-1)

    return TrajectoryBatch(
        states=bg_5m[:, t0:, None],
        actions=ins_5m[:, t0:, None],
        disturbances=dist_5m[:, t0:, :],
        scenario_type=[scenario_type] * n_episodes,
        split=split,
        system_id="uva_padova",
        measured_history=measured_history,
    )


def generate_uva_padova_dataset(
    seed: int = 0,
    *,
    n_train: int = 300,
    n_cal_id: int = 120,
    n_cal_control: int = 120,
    n_test_per_split: int = 300,
    cache_dir: str | Path | None = None,
) -> dict[str, TrajectoryBatch]:
    """Generate (or load cached) independent partially-observed UVa/Padova T1D splits for ``seed``."""
    expected_meta = {
        "system": "uva_padova_v2",
        "seed": int(seed),
        "n_train": int(n_train),
        "n_cal_id": int(n_cal_id),
        "n_cal_control": int(n_cal_control),
        "n_test_per_split": int(n_test_per_split),
        "history_steps": HISTORY_STEPS,
        "horizon_steps": HORIZON_STEPS,
    }
    seed_dir = Path(cache_dir) / f"seed_{int(seed)}" if cache_dir is not None else None
    if seed_dir is not None and (seed_dir / "cache_meta.json").is_file():
        saved = json.loads((seed_dir / "cache_meta.json").read_text(encoding="utf-8"))
        if saved.get("params") == expected_meta and all((seed_dir / f"{s}.npz").is_file() for s in saved.get("splits", [])):
            return load_dataset(seed_dir)

    rng = np.random.default_rng(30_000 + int(seed) * 1009)
    dataset = {
        "model_train": _generate_split(
            split="model_train",
            scenario_type="nominal",
            n_episodes=n_train,
            patient_pool=TRAIN_PATIENTS,
            bolus_scale_ranges=[(0.85, 1.15)],
            meal_grams_range=(25.0, 65.0),
            rng=rng,
        ),
        "judge_calibration_id": _generate_split(
            split="judge_calibration_id",
            scenario_type="nominal",
            n_episodes=n_cal_id,
            patient_pool=TRAIN_PATIENTS,
            bolus_scale_ranges=[(0.85, 1.15)],
            meal_grams_range=(25.0, 65.0),
            rng=rng,
        ),
        "judge_calibration_control": _generate_split(
            split="judge_calibration_control",
            scenario_type="moderate_dosing_shift",
            n_episodes=n_cal_control,
            patient_pool=TRAIN_PATIENTS,
            bolus_scale_ranges=[(0.55, 0.75), (1.25, 1.50)],
            meal_grams_range=(25.0, 65.0),
            rng=rng,
        ),
        "judge_test_id_holdout": _generate_split(
            split="judge_test_id_holdout",
            scenario_type="nominal_holdout",
            n_episodes=n_test_per_split,
            patient_pool=TRAIN_PATIENTS,
            bolus_scale_ranges=[(0.85, 1.15)],
            meal_grams_range=(25.0, 65.0),
            rng=rng,
        ),
        "judge_test_dosing_shift": _generate_split(
            split="judge_test_dosing_shift",
            scenario_type="counterfactual_dosing_shift",
            n_episodes=n_test_per_split,
            patient_pool=TRAIN_PATIENTS,
            bolus_scale_ranges=[(0.25, 0.50), (1.60, 2.20)],
            meal_grams_range=(25.0, 65.0),
            rng=rng,
        ),
        "judge_test_patient_meal_shift": _generate_split(
            split="judge_test_patient_meal_shift",
            scenario_type="unseen_patient_heavy_meal",
            n_episodes=n_test_per_split,
            patient_pool=HELD_OUT_PATIENTS,
            bolus_scale_ranges=[(0.85, 1.15)],
            meal_grams_range=(75.0, 120.0),
            rng=rng,
        ),
        "judge_test_combined_shift": _generate_split(
            split="judge_test_combined_shift",
            scenario_type="unseen_patient_heavy_meal_dosing",
            n_episodes=n_test_per_split,
            patient_pool=HELD_OUT_PATIENTS,
            bolus_scale_ranges=[(0.25, 0.50), (1.60, 2.20)],
            meal_grams_range=(75.0, 120.0),
            rng=rng,
        ),
    }

    if seed_dir is not None:
        save_dataset(dataset, seed_dir)
        (seed_dir / "cache_meta.json").write_text(
            json.dumps({"params": expected_meta, "splits": sorted(dataset)}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return dataset
