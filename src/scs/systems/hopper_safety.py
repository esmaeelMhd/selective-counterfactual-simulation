"""Continuous-control Hopper-v5 safety environment and counterfactual shift generator for v4."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from scs.data.schemas import load_dataset, save_dataset
from scs.systems.base import TrajectoryBatch

PHYSICAL_STATE_DIM = 11
ACTION_DIM = 3
HEALTHY_Z_MIN = 0.7
HEALTHY_ANGLE_MAX = 0.2
ACTION_CLIP_NOMINAL = 0.65
ACTION_CLIP_ENV = 1.0


def _require_mujoco():
    try:
        import gymnasium as gym
        import mujoco  # noqa: F401
    except ImportError as exc:
        raise ImportError("HopperSafetySystem requires optional extra: pip install -e '.[control]'") from exc
    return gym


def append_deterministic_distractors(
    states: np.ndarray,
    n_distractors: int,
    seed: int,
) -> np.ndarray:
    """Append ``n_distractors`` bounded deterministic coupled-oscillator channels."""
    arr = np.asarray(states, dtype=float)
    if n_distractors <= 0:
        return arr.copy()
    if arr.ndim != 3:
        raise ValueError("states must have shape (batch, horizon + 1, state_dim)")
    n_rows, length, _ = arr.shape
    rng = np.random.default_rng(int(seed))
    t = np.arange(length, dtype=float)[None, :, None]
    omega = rng.uniform(0.15, 0.55, size=(n_rows, 1, n_distractors))
    phase1 = rng.uniform(0.0, 2.0 * np.pi, size=(n_rows, 1, n_distractors))
    phase2 = rng.uniform(0.0, 2.0 * np.pi, size=(n_rows, 1, n_distractors))
    amp = rng.uniform(0.5, 1.0, size=(n_rows, 1, n_distractors))
    osc = amp * np.sin(omega * t + phase1) + 0.3 * np.cos(0.5 * omega * t + phase2)
    return np.concatenate([arr, osc], axis=-1)


@dataclass
class HopperSafetySystem:
    """Gymnasium MuJoCo Hopper-v5 wrapper implementing ``SafetySystem``."""

    n_distractors: int = 0
    healthy_z_min: float = HEALTHY_Z_MIN
    healthy_angle_max: float = HEALTHY_ANGLE_MAX

    def __post_init__(self) -> None:
        if int(self.n_distractors) < 0:
            raise ValueError("n_distractors must be non-negative")
        self.n_distractors = int(self.n_distractors)
        self.system_id: str = "hopper_v5" if self.n_distractors == 0 else f"hopper_v5_d{self.n_distractors}"
        self.state_dim: int = PHYSICAL_STATE_DIM + self.n_distractors
        self.action_dim: int = ACTION_DIM
        self.disturbance_dim: int = 0
        self.event_names: tuple[str, ...] = ("unsafe_fall",)
        self.has_full_state_invariants: bool = False
        mask = np.zeros(self.state_dim, dtype=bool)
        mask[:PHYSICAL_STATE_DIM] = True
        self.physical_state_mask: np.ndarray = mask

    def evaluate_step_events(self, states: np.ndarray) -> np.ndarray:
        """Step-level boolean fall violation with shape ``(batch, horizon + 1, 1)``."""
        arr = np.asarray(states, dtype=float)
        if arr.ndim != 3 or arr.shape[-1] < PHYSICAL_STATE_DIM:
            raise ValueError("states must have shape (batch, horizon + 1, state_dim >= 11)")
        z = arr[..., 0]
        angle = arr[..., 1]
        unsafe = (~np.isfinite(z)) | (~np.isfinite(angle)) | (z < self.healthy_z_min) | (np.abs(angle) > self.healthy_angle_max)
        return unsafe[..., None].astype(bool)

    def evaluate_events(self, states: np.ndarray) -> np.ndarray:
        """Trajectory-level boolean fall violation over ``t in [1, H]``, shape ``(batch, 1)``."""
        step_events = self.evaluate_step_events(states)
        return np.any(step_events[:, 1:, :], axis=1).astype(bool)

    def invariant_residual(self, states: np.ndarray, actions: np.ndarray, disturbances: np.ndarray, dt: float) -> np.ndarray:
        del states, actions, disturbances, dt
        raise RuntimeError("HopperSafetySystem does not expose analytical full-state invariant_residual")

    def repair_amount(self, raw_states: np.ndarray, repaired_states: np.ndarray) -> float:
        del raw_states, repaired_states
        raise RuntimeError("HopperSafetySystem does not expose analytical repair_amount")


@dataclass
class LinearFeedbackPolicy:
    """Lightweight normalized linear feedback policy trained with deterministic ARS."""

    weights: np.ndarray  # (action_dim, 11)
    bias: np.ndarray  # (action_dim,)
    obs_mean: np.ndarray  # (11,)
    obs_std: np.ndarray  # (11,)
    action_clip: float = ACTION_CLIP_NOMINAL

    def act(self, obs: np.ndarray) -> np.ndarray:
        norm = (np.asarray(obs, dtype=float)[:PHYSICAL_STATE_DIM] - self.obs_mean) / self.obs_std
        raw = self.weights @ norm + self.bias
        return np.clip(raw, -self.action_clip, self.action_clip)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self.weights,
            bias=self.bias,
            obs_mean=self.obs_mean,
            obs_std=self.obs_std,
            action_clip=np.asarray(self.action_clip, dtype=float),
        )

    @classmethod
    def load(cls, path: Path) -> LinearFeedbackPolicy:
        data = np.load(path, allow_pickle=False)
        return cls(
            weights=np.asarray(data["weights"], dtype=float),
            bias=np.asarray(data["bias"], dtype=float),
            obs_mean=np.asarray(data["obs_mean"], dtype=float),
            obs_std=np.asarray(data["obs_std"], dtype=float),
            action_clip=float(data["action_clip"].tolist()),
        )


def _eval_ars_policy(
    env,
    weights: np.ndarray,
    bias: np.ndarray,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    action_clip: float,
    episode_seed: int,
    max_steps: int,
) -> tuple[float, list[np.ndarray]]:
    obs, _ = env.reset(seed=int(episode_seed))
    total_reward = 0.0
    visited = [np.asarray(obs, dtype=float)]
    for _ in range(max_steps):
        norm = (obs - obs_mean) / obs_std
        action = np.clip(weights @ norm + bias, -action_clip, action_clip)
        obs, reward, _terminated, _truncated, _info = env.step(action)
        visited.append(np.asarray(obs, dtype=float))
        healthy = (float(obs[0]) >= HEALTHY_Z_MIN) and (abs(float(obs[1])) <= HEALTHY_ANGLE_MAX)
        if not healthy:
            break
        total_reward += float(reward) + 1.0
    return total_reward, visited


def train_or_load_hopper_policy(
    seed: int,
    *,
    policy_iters: int = 35,
    n_directions: int = 16,
    top_k: int = 8,
    max_steps: int = 120,
    action_clip: float = ACTION_CLIP_NOMINAL,
    cache_dir: Path | None = None,
) -> LinearFeedbackPolicy:
    """Deterministically train (or load cached) a lightweight CPU ARS hopping controller."""
    if cache_dir is not None:
        cached = Path(cache_dir) / f"policy_seed_{int(seed)}_i{int(policy_iters)}.npz"
        if cached.is_file():
            return LinearFeedbackPolicy.load(cached)
    gym = _require_mujoco()
    env = gym.make("Hopper-v5", terminate_when_unhealthy=False)
    rng = np.random.default_rng(10_000 + int(seed) * 97)
    weights = np.zeros((ACTION_DIM, PHYSICAL_STATE_DIM), dtype=float)
    bias = np.zeros(ACTION_DIM, dtype=float)
    obs_mean = np.zeros(PHYSICAL_STATE_DIM, dtype=float)
    obs_std = np.ones(PHYSICAL_STATE_DIM, dtype=float)
    obs_count = 0
    obs_m2 = np.zeros(PHYSICAL_STATE_DIM, dtype=float)
    step_size = 0.04
    noise_std = 0.05
    best_score = -float("inf")
    best_params = (weights.copy(), bias.copy(), obs_mean.copy(), obs_std.copy())
    try:
        for iteration in range(int(policy_iters)):
            deltas_w = rng.normal(0.0, 1.0, size=(n_directions, ACTION_DIM, PHYSICAL_STATE_DIM))
            deltas_b = rng.normal(0.0, 1.0, size=(n_directions, ACTION_DIM))
            pos_rewards = np.empty(n_directions, dtype=float)
            neg_rewards = np.empty(n_directions, dtype=float)
            new_obs: list[np.ndarray] = []
            ep_seed = 50_000 + int(seed) * 1_000 + iteration
            for idx in range(n_directions):
                r_pos, obs_pos = _eval_ars_policy(
                    env,
                    weights + noise_std * deltas_w[idx],
                    bias + noise_std * deltas_b[idx],
                    obs_mean,
                    obs_std,
                    action_clip,
                    ep_seed + idx,
                    max_steps,
                )
                r_neg, obs_neg = _eval_ars_policy(
                    env,
                    weights - noise_std * deltas_w[idx],
                    bias - noise_std * deltas_b[idx],
                    obs_mean,
                    obs_std,
                    action_clip,
                    ep_seed + idx,
                    max_steps,
                )
                pos_rewards[idx] = r_pos
                neg_rewards[idx] = r_neg
                new_obs.extend(obs_pos)
                new_obs.extend(obs_neg)
            # Welford-style batch update on collected observations
            obs_arr = np.asarray(new_obs, dtype=float)
            batch_n = len(obs_arr)
            batch_mean = obs_arr.mean(axis=0)
            batch_var = obs_arr.var(axis=0)
            if obs_count == 0:
                obs_mean = batch_mean
                obs_m2 = batch_var * batch_n
                obs_count = batch_n
            else:
                delta = batch_mean - obs_mean
                new_count = obs_count + batch_n
                obs_mean = obs_mean + delta * (batch_n / new_count)
                obs_m2 = obs_m2 + batch_var * batch_n + (delta**2) * (obs_count * batch_n / new_count)
                obs_count = new_count
            obs_std = np.maximum(np.sqrt(obs_m2 / max(obs_count, 1)), 1e-2)

            max_r = np.maximum(pos_rewards, neg_rewards)
            order = np.argsort(max_r)[::-1][: min(top_k, n_directions)]
            selected_rewards = np.concatenate([pos_rewards[order], neg_rewards[order]])
            sigma_r = float(np.std(selected_rewards))
            if sigma_r > 1e-6:
                diff = pos_rewards[order] - neg_rewards[order]
                weights += (step_size / (len(order) * sigma_r)) * np.tensordot(diff, deltas_w[order], axes=(0, 0))
                bias += (step_size / (len(order) * sigma_r)) * np.tensordot(diff, deltas_b[order], axes=(0, 0))
            check_r, _ = _eval_ars_policy(env, weights, bias, obs_mean, obs_std, action_clip, ep_seed, max_steps)
            if check_r > best_score:
                best_score = check_r
                best_params = (weights.copy(), bias.copy(), obs_mean.copy(), obs_std.copy())
    finally:
        env.close()

    policy = LinearFeedbackPolicy(*best_params, action_clip=action_clip)
    if cache_dir is not None:
        policy.save(Path(cache_dir) / f"policy_seed_{int(seed)}_i{int(policy_iters)}.npz")
    return policy


def _rollout_open_loop(env, qpos: np.ndarray, qvel: np.ndarray, actions: np.ndarray) -> np.ndarray:
    env.unwrapped.set_state(qpos.copy(), qvel.copy())
    states = np.empty((len(actions) + 1, PHYSICAL_STATE_DIM), dtype=float)
    states[0] = np.concatenate([qpos[1:], qvel]).astype(float)
    for step, act in enumerate(actions):
        obs, _reward, _term, _trunc, _info = env.step(act)
        states[step + 1] = np.asarray(obs, dtype=float)
    return states


def _collect_nominal_windows(
    env,
    policy: LinearFeedbackPolicy,
    *,
    count: int,
    horizon: int,
    rng: np.random.Generator,
    episode_seed_base: int,
    elevated_noise_prob: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Collect ``count`` healthy-start nominal windows and return states, actions, and snapshots."""
    states_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    snapshots: list[tuple[np.ndarray, np.ndarray]] = []
    ep_idx = 0
    while len(states_list) < count:
        obs, _ = env.reset(seed=episode_seed_base + ep_idx)
        ep_idx += 1
        # Advance a random warm-up prefix (0..65 steps) under nominal policy to sample mid-stride states
        warmup = int(rng.integers(0, 66))
        healthy = True
        for _ in range(warmup):
            act = np.clip(policy.act(obs) + rng.normal(0.0, 0.10, size=ACTION_DIM), -ACTION_CLIP_NOMINAL, ACTION_CLIP_NOMINAL)
            obs, _r, _t, _tr, _i = env.step(act)
            if float(obs[0]) < HEALTHY_Z_MIN + 0.04 or abs(float(obs[1])) > HEALTHY_ANGLE_MAX - 0.02:
                healthy = False
                break
        if not healthy:
            continue
        qpos = env.unwrapped.data.qpos.copy()
        qvel = env.unwrapped.data.qvel.copy()
        is_perturbed = float(rng.random()) < elevated_noise_prob
        if is_perturbed:
            # In-envelope mid-stride stumble perturbation (strictly healthy at t=0) so nominal train/cal
            # contains natural ~15-25% fall transitions whose outcome depends on dynamics + control actions.
            tilt_sign = -1.0 if float(rng.random()) < 0.5 else 1.0
            qpos[1] = max(float(qpos[1]), 0.88)
            qpos[2] = float(np.clip(tilt_sign * rng.uniform(0.10, 0.175), -(HEALTHY_ANGLE_MAX - 0.02), HEALTHY_ANGLE_MAX - 0.02))
            qvel[2] += tilt_sign * float(rng.uniform(0.9, 2.4))
            env.unwrapped.set_state(qpos.copy(), qvel.copy())
            obs = np.concatenate([qpos[1:], qvel]).astype(float)
        noise_sigma = 0.30 if is_perturbed else 0.08
        policy_gain = 0.5 if is_perturbed else 1.0
        seq_states = np.empty((horizon + 1, PHYSICAL_STATE_DIM), dtype=float)
        seq_actions = np.empty((horizon, ACTION_DIM), dtype=float)
        seq_states[0] = np.asarray(obs, dtype=float)
        cur_obs = np.asarray(obs, dtype=float)
        for step in range(horizon):
            act = np.clip(
                policy_gain * policy.act(cur_obs) + rng.normal(0.0, noise_sigma, size=ACTION_DIM),
                -ACTION_CLIP_NOMINAL,
                ACTION_CLIP_NOMINAL,
            )
            seq_actions[step] = act
            next_obs, _r, _t, _tr, _i = env.step(act)
            cur_obs = np.asarray(next_obs, dtype=float)
            seq_states[step + 1] = cur_obs
        states_list.append(seq_states)
        actions_list.append(seq_actions)
        snapshots.append((qpos, qvel))
    return np.stack(states_list, axis=0), np.stack(actions_list, axis=0), snapshots


def _build_batch(
    system: HopperSafetySystem,
    states_phys: np.ndarray,
    actions: np.ndarray,
    *,
    scenario_type: str,
    split: str,
    distractor_seed: int,
) -> TrajectoryBatch:
    states = append_deterministic_distractors(states_phys, system.n_distractors, seed=distractor_seed)
    n, horizon, _ = actions.shape
    step_events = system.evaluate_step_events(states)
    event_labels = system.evaluate_events(states)
    return TrajectoryBatch(
        states=states,
        actions=actions,
        disturbances=np.zeros((n, horizon, 0), dtype=float),
        scenario_type=[scenario_type] * n,
        split=split,
        system_id=system.system_id,
        event_labels=event_labels,
        event_names=system.event_names,
        step_events=step_events,
    )


def generate_hopper_spike_dataset(
    seed: int,
    *,
    horizon: int = 40,
    n_train: int = 300,
    n_cal_id: int = 150,
    n_cal_shift: int = 150,
    n_test_id: int = 200,
    n_test_action_shift: int = 400,
    n_test_boundary_combo: int = 400,
    n_distractors: int = 0,
    policy_iters: int = 35,
    cache_dir: Path | None = None,
) -> dict[str, TrajectoryBatch]:
    """Generate (or load cached) disjoint train/calibration/test Hopper-v5 counterfactual splits."""
    expected_meta: dict[str, Any] = {
        "seed": int(seed),
        "horizon": int(horizon),
        "n_train": int(n_train),
        "n_cal_id": int(n_cal_id),
        "n_cal_shift": int(n_cal_shift),
        "n_test_id": int(n_test_id),
        "n_test_action_shift": int(n_test_action_shift),
        "n_test_boundary_combo": int(n_test_boundary_combo),
        "n_distractors": int(n_distractors),
        "policy_iters": int(policy_iters),
        "version": 2,
    }
    split_cache: Path | None = None
    if cache_dir is not None:
        split_cache = Path(cache_dir) / f"seed_{int(seed)}_d{int(n_distractors)}"
        meta_path = split_cache / "cache_meta.json"
        if meta_path.is_file():
            stored = json.loads(meta_path.read_text(encoding="utf-8"))
            if stored.get("params") == expected_meta and all(
                (split_cache / f"{name}.npz").is_file() for name in stored.get("splits", [])
            ):
                return load_dataset(split_cache)

    gym = _require_mujoco()
    system = HopperSafetySystem(n_distractors=n_distractors)
    policy = train_or_load_hopper_policy(seed=seed, policy_iters=policy_iters, cache_dir=cache_dir)
    env = gym.make("Hopper-v5", terminate_when_unhealthy=False)
    base_seed = 100_000 * (int(seed) + 1)
    try:
        train_s, train_a, _ = _collect_nominal_windows(
            env,
            policy,
            count=n_train,
            horizon=horizon,
            rng=np.random.default_rng(base_seed + 1),
            episode_seed_base=base_seed + 10_000,
            elevated_noise_prob=0.25,
        )
        cal_id_s, cal_id_a, _ = _collect_nominal_windows(
            env,
            policy,
            count=n_cal_id,
            horizon=horizon,
            rng=np.random.default_rng(base_seed + 2),
            episode_seed_base=base_seed + 20_000,
            elevated_noise_prob=0.25,
        )
        # Calibration mild shift: fresh episodes + 1.15x..1.30x action scale + mild jitter
        cal_rng = np.random.default_rng(base_seed + 3)
        _, cal_base_a, cal_snaps = _collect_nominal_windows(
            env,
            policy,
            count=n_cal_shift,
            horizon=horizon,
            rng=cal_rng,
            episode_seed_base=base_seed + 30_000,
            elevated_noise_prob=0.15,
        )
        cal_shift_s = np.empty((n_cal_shift, horizon + 1, PHYSICAL_STATE_DIM), dtype=float)
        cal_shift_a = np.empty((n_cal_shift, horizon, ACTION_DIM), dtype=float)
        for idx, (qpos, qvel) in enumerate(cal_snaps):
            scale = float(cal_rng.uniform(1.15, 1.30))
            jitter = cal_rng.normal(0.0, 0.08, size=(horizon, ACTION_DIM))
            act = np.clip(cal_base_a[idx] * scale + jitter, -ACTION_CLIP_ENV, ACTION_CLIP_ENV)
            cal_shift_a[idx] = act
            cal_shift_s[idx] = _rollout_open_loop(env, qpos, qvel, act)

        # Test ID: fresh episodes
        test_id_s, test_id_a, _ = _collect_nominal_windows(
            env,
            policy,
            count=n_test_id,
            horizon=horizon,
            rng=np.random.default_rng(base_seed + 4),
            episode_seed_base=base_seed + 40_000,
            elevated_noise_prob=0.20,
        )

        # Test action shift: fresh episodes + 1.35x..1.55x torque scaling
        act_rng = np.random.default_rng(base_seed + 5)
        _, test_base_a, act_snaps = _collect_nominal_windows(
            env,
            policy,
            count=n_test_action_shift,
            horizon=horizon,
            rng=act_rng,
            episode_seed_base=base_seed + 50_000,
            elevated_noise_prob=0.15,
        )
        test_act_s = np.empty((n_test_action_shift, horizon + 1, PHYSICAL_STATE_DIM), dtype=float)
        test_act_a = np.empty((n_test_action_shift, horizon, ACTION_DIM), dtype=float)
        for idx, (qpos, qvel) in enumerate(act_snaps):
            scale = float(act_rng.uniform(1.35, 1.55))
            bias = act_rng.uniform(-0.35, 0.35, size=(1, ACTION_DIM))
            act = np.clip(test_base_a[idx] * scale + bias, -ACTION_CLIP_ENV, ACTION_CLIP_ENV)
            test_act_a[idx] = act
            test_act_s[idx] = _rollout_open_loop(env, qpos, qvel, act)

        # Test boundary combo: healthy elevated-tilt boundary starts + strictly in-range [-0.65, 0.65]
        # chunk-permuted / phase-shifted nominal actions so action-only support stays ID-like.
        bnd_rng = np.random.default_rng(base_seed + 6)
        _, bnd_base_a, bnd_snaps = _collect_nominal_windows(
            env,
            policy,
            count=n_test_boundary_combo,
            horizon=horizon,
            rng=bnd_rng,
            episode_seed_base=base_seed + 60_000,
            elevated_noise_prob=0.15,
        )
        test_bnd_s = np.empty((n_test_boundary_combo, horizon + 1, PHYSICAL_STATE_DIM), dtype=float)
        test_bnd_a = np.empty((n_test_boundary_combo, horizon, ACTION_DIM), dtype=float)
        n_chunks = 4
        for idx, (qpos, qvel) in enumerate(bnd_snaps):
            mod_qpos = qpos.copy()
            mod_qvel = qvel.copy()
            # Keep strictly healthy at t=0 (|theta_0| in [0.10, 0.19], z_0 >= 0.90)
            sign = -1.0 if float(bnd_rng.random()) < 0.5 else 1.0
            mod_qpos[1] = max(float(mod_qpos[1]), 0.95)
            mod_qpos[2] = sign * float(bnd_rng.uniform(0.10, 0.19))
            mod_qvel[2] += sign * float(bnd_rng.uniform(0.10, 0.45))
            # Chunk-permute actions from another nominal trajectory, keeping torques strictly in [-0.65, 0.65]
            donor = bnd_base_a[(idx + int(bnd_rng.integers(1, max(n_test_boundary_combo, 2)))) % n_test_boundary_combo]
            chunks = np.array_split(donor, n_chunks, axis=0)
            perm = bnd_rng.permutation(n_chunks)
            permuted = np.concatenate([chunks[p] for p in perm], axis=0)
            shift = int(bnd_rng.integers(1, max(horizon // 2, 2)))
            act = np.clip(np.roll(permuted, shift=shift, axis=0), -ACTION_CLIP_NOMINAL, ACTION_CLIP_NOMINAL)
            test_bnd_a[idx] = act
            test_bnd_s[idx] = _rollout_open_loop(env, mod_qpos, mod_qvel, act)
    finally:
        env.close()

    dataset = {
        "model_train": _build_batch(system, train_s, train_a, scenario_type="nominal", split="model_train", distractor_seed=base_seed + 101),
        "judge_calibration_id": _build_batch(system, cal_id_s, cal_id_a, scenario_type="nominal", split="judge_calibration_id", distractor_seed=base_seed + 102),
        "judge_calibration_shift": _build_batch(system, cal_shift_s, cal_shift_a, scenario_type="cal_shift", split="judge_calibration_shift", distractor_seed=base_seed + 103),
        "judge_test_id": _build_batch(system, test_id_s, test_id_a, scenario_type="nominal", split="judge_test_id", distractor_seed=base_seed + 104),
        "judge_test_action_shift": _build_batch(system, test_act_s, test_act_a, scenario_type="action_shift", split="judge_test_action_shift", distractor_seed=base_seed + 105),
        "judge_test_boundary_combo": _build_batch(system, test_bnd_s, test_bnd_a, scenario_type="boundary_combo", split="judge_test_boundary_combo", distractor_seed=base_seed + 106),
    }

    if split_cache is not None:
        split_cache.mkdir(parents=True, exist_ok=True)
        for stale in split_cache.glob("*.npz"):
            stale.unlink()
        save_dataset(dataset, split_cache)
        payload = {"params": expected_meta, "splits": sorted(dataset)}
        (split_cache / "cache_meta.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dataset
