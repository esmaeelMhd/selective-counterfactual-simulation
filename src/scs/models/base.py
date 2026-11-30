from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Protocol

import numpy as np

from scs.systems.base import TrajectoryBatch


@dataclass(frozen=True)
class RolloutArtifacts:
    """Unified rollout output for reconstructive and latent-only world models."""

    states: np.ndarray | None
    state_samples: np.ndarray | None = None
    latents: np.ndarray | None = None
    latent_samples: np.ndarray | None = None
    latents_aligned: bool = True
    event_probs: np.ndarray | None = None
    event_preds: np.ndarray | None = None

    def __post_init__(self) -> None:
        batch_size: int | None = None
        horizon_plus_one: int | None = None
        if self.states is not None:
            states = np.asarray(self.states, dtype=float)
            object.__setattr__(self, "states", states)
            if states.ndim != 3:
                raise ValueError("states must have shape (batch, horizon + 1, state_dim)")
            batch_size, horizon_plus_one = int(states.shape[0]), int(states.shape[1])
        if self.state_samples is not None:
            samples = np.asarray(self.state_samples, dtype=float)
            object.__setattr__(self, "state_samples", samples)
            if samples.ndim != 4 or samples.shape[0] < 1:
                raise ValueError("state_samples must have shape (n_samples, batch, horizon + 1, state_dim)")
            if batch_size is not None and (samples.shape[1] != batch_size or samples.shape[2] != horizon_plus_one):
                raise ValueError("state_samples batch/horizon must match states")
            batch_size, horizon_plus_one = int(samples.shape[1]), int(samples.shape[2])
        if self.latents is not None:
            latents = np.asarray(self.latents, dtype=float)
            object.__setattr__(self, "latents", latents)
            if latents.ndim != 3:
                raise ValueError("latents must have shape (batch, horizon + 1, latent_dim)")
            if batch_size is not None and (latents.shape[0] != batch_size or latents.shape[1] != horizon_plus_one):
                raise ValueError("latents batch/horizon must match rollout batch/horizon")
            batch_size, horizon_plus_one = int(latents.shape[0]), int(latents.shape[1])
        if self.latent_samples is not None:
            lsamples = np.asarray(self.latent_samples, dtype=float)
            object.__setattr__(self, "latent_samples", lsamples)
            if lsamples.ndim != 4 or lsamples.shape[0] < 1:
                raise ValueError("latent_samples must have shape (n_samples, batch, horizon + 1, latent_dim)")
            if batch_size is not None and (lsamples.shape[1] != batch_size or lsamples.shape[2] != horizon_plus_one):
                raise ValueError("latent_samples batch/horizon must match rollout batch/horizon")
            batch_size, horizon_plus_one = int(lsamples.shape[1]), int(lsamples.shape[2])
        if self.event_probs is not None:
            probs = np.asarray(self.event_probs, dtype=float)
            object.__setattr__(self, "event_probs", probs)
            if probs.ndim != 2 or probs.shape[1] < 1:
                raise ValueError("event_probs must have shape (batch, n_events)")
            if batch_size is not None and probs.shape[0] != batch_size:
                raise ValueError("event_probs batch size must match rollout batch size")
        if self.event_preds is not None:
            preds = np.asarray(self.event_preds, dtype=bool)
            object.__setattr__(self, "event_preds", preds)
            if preds.ndim != 2 or preds.shape[1] < 1:
                raise ValueError("event_preds must have shape (batch, n_events)")
            if batch_size is not None and preds.shape[0] != batch_size:
                raise ValueError("event_preds batch size must match rollout batch size")
            if self.event_probs is not None and preds.shape != self.event_probs.shape:
                raise ValueError("event_preds shape must match event_probs shape")


class SimulatorModel(Protocol):
    """Interface for learned or baseline open-loop simulators."""

    model_id: str

    def fit(self, train: TrajectoryBatch) -> None:
        """Fit the model on a training trajectory batch."""

    def predict_rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return predicted states with shape ``(horizon + 1, state_dim)``.

        ``history`` is an optional window of measured variables. Existing
        models ignore it, so the three-argument call is unchanged.
        """

    def predict_rollout_samples(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """Return sampled rollouts with shape ``(n_samples, horizon + 1, state_dim)``."""


def flatten_supervised(batch: TrajectoryBatch) -> tuple[np.ndarray, np.ndarray]:
    states_t = batch.states[:, :-1, :]
    next_states = batch.states[:, 1:, :]
    features = np.concatenate([states_t, batch.actions, batch.disturbances], axis=-1)
    targets = next_states - states_t
    return features.reshape(-1, features.shape[-1]), targets.reshape(-1, targets.shape[-1])


def validate_rollout_inputs(
    initial_state: np.ndarray,
    actions: np.ndarray,
    disturbances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    initial_state = np.asarray(initial_state, dtype=float)
    actions = np.asarray(actions, dtype=float)
    disturbances = np.asarray(disturbances, dtype=float)
    if initial_state.ndim != 1:
        raise ValueError("initial_state must have shape (state_dim,)")
    if actions.ndim != 2:
        raise ValueError("actions must have shape (horizon, action_dim)")
    if disturbances.ndim != 2:
        raise ValueError("disturbances must have shape (horizon, disturbance_dim)")
    if len(actions) != len(disturbances):
        raise ValueError("actions and disturbances must have the same horizon")
    return initial_state, actions, disturbances


def validate_rollout_batch(
    initial_states: np.ndarray,
    actions: np.ndarray,
    disturbances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    initial_states = np.asarray(initial_states, dtype=float)
    actions = np.asarray(actions, dtype=float)
    disturbances = np.asarray(disturbances, dtype=float)
    if initial_states.ndim != 2:
        raise ValueError("initial_states must have shape (batch, state_dim)")
    if actions.ndim != 3 or disturbances.ndim != 3:
        raise ValueError("actions and disturbances must have shape (batch, horizon, dim)")
    if initial_states.shape[0] != actions.shape[0] or actions.shape[:2] != disturbances.shape[:2]:
        raise ValueError("batch rollout inputs must share batch and horizon")
    return initial_states, actions, disturbances


def validate_history(history: np.ndarray | None, batch_size: int) -> None:
    """Check an optional measured-history window of shape (batch, window, n_measured)."""
    if history is None:
        return
    history = np.asarray(history, dtype=float)
    if history.ndim != 3 or history.shape[0] != batch_size or history.shape[1] < 1 or history.shape[2] < 1:
        raise ValueError("history must have shape (batch, window, n_measured)")
    if not np.isfinite(history).all():
        raise ValueError("history contains non-finite values")


def rollout_from_delta(
    delta_batch,
    initial_states: np.ndarray,
    actions: np.ndarray,
    disturbances: np.ndarray,
    noise: np.ndarray | None = None,
    project=None,
) -> np.ndarray:
    """Recursive batch rollout.

    ``noise`` has shape (batch, horizon, state_dim). ``project(step, states)``
    may overwrite channels of each predicted state, such as flows that the
    plant sets from the influent, before that state is fed back.
    """
    n_rows, horizon, _ = actions.shape
    states = np.empty((n_rows, horizon + 1, initial_states.shape[-1]), dtype=float)
    states[:, 0] = initial_states
    for step in range(horizon):
        delta = np.asarray(delta_batch(states[:, step], actions[:, step], disturbances[:, step]), dtype=float)
        states[:, step + 1] = states[:, step] + delta
        if noise is not None:
            states[:, step + 1] = states[:, step + 1] + noise[:, step]
        if project is not None:
            states[:, step + 1] = project(step, states[:, step + 1])
    return states



def subset_batch(batch: TrajectoryBatch, rows: slice) -> TrajectoryBatch:
    """The trajectories in ``rows``, with the same split and system labels."""
    history = None if batch.measured_history is None else batch.measured_history[rows]
    event_labels = None if batch.event_labels is None else batch.event_labels[rows]
    step_events = None if batch.step_events is None else batch.step_events[rows]
    return TrajectoryBatch(
        states=batch.states[rows],
        actions=batch.actions[rows],
        disturbances=batch.disturbances[rows],
        scenario_type=list(batch.scenario_type[rows]),
        split=batch.split,
        system_id=batch.system_id,
        measured_history=history,
        event_labels=event_labels,
        event_names=batch.event_names,
        step_events=step_events,
    )


def time_blocked_split(n_rows: int, fraction: float, gap: int) -> tuple[slice, slice]:
    """Fit rows and validation rows from one training batch, in trajectory order.

    The validation rows are the last ``fraction`` of the trajectories. ``gap``
    trajectories before them are dropped, so that no fit window overlaps a
    validation window in time. This assumes trajectories are stored in time
    order, as the BSM1 generator writes them.
    """
    if not 0.0 < fraction < 1.0 or gap < 0:
        raise ValueError("fraction must be in (0, 1) and gap must not be negative")
    n_validation = max(1, int(round(n_rows * fraction)))
    stop = n_rows - n_validation - gap
    if stop < 1:
        raise ValueError(f"{n_rows} trajectories are too few for a validation block of {n_validation} and a gap of {gap}")
    return slice(0, stop), slice(n_rows - n_validation, n_rows)


def predict_rollouts_compat(
    model,
    initial_states: np.ndarray,
    actions: np.ndarray,
    disturbances: np.ndarray,
    history: np.ndarray | None = None,
    project=None,
) -> np.ndarray:
    """Batch rollout that falls back to per-scenario ``predict_rollout`` for custom adapters."""
    if hasattr(model, "predict_rollouts"):
        sig = inspect.signature(model.predict_rollouts)
        kwargs: dict[str, object] = {}
        if "history" in sig.parameters:
            kwargs["history"] = history
        if "project" in sig.parameters:
            kwargs["project"] = project
        return np.asarray(model.predict_rollouts(initial_states, actions, disturbances, **kwargs), dtype=float)
    initial_states, actions, disturbances = validate_rollout_batch(initial_states, actions, disturbances)
    validate_history(history, initial_states.shape[0])
    sig = inspect.signature(model.predict_rollout)
    accepts_history = "history" in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )
    rolled = []
    for index in range(initial_states.shape[0]):
        if accepts_history and history is not None:
            pred = model.predict_rollout(
                initial_states[index], actions[index], disturbances[index], history=history[index]
            )
        else:
            pred = model.predict_rollout(initial_states[index], actions[index], disturbances[index])
        rolled.append(np.asarray(pred, dtype=float))
    stacked = np.stack(rolled, axis=0)
    if project is not None:
        for step in range(actions.shape[1]):
            stacked[:, step + 1, :] = np.asarray(project(step, stacked[:, step + 1, :]), dtype=float)
    return stacked


def predict_artifacts_compat(
    model,
    initial_states: np.ndarray,
    actions: np.ndarray,
    disturbances: np.ndarray,
    history: np.ndarray | None = None,
    n_samples: int = 0,
    project=None,
    evaluate_events=None,
) -> RolloutArtifacts:
    """Return ``RolloutArtifacts`` for both native v4 models and legacy v3 ``SimulatorModel``s."""
    initial_states, actions, disturbances = validate_rollout_batch(initial_states, actions, disturbances)
    validate_history(history, initial_states.shape[0])
    if hasattr(model, "predict_rollout_artifacts"):
        sig = inspect.signature(model.predict_rollout_artifacts)
        kwargs: dict[str, object] = {}
        for name, value in (
            ("history", history),
            ("n_samples", int(n_samples)),
            ("project", project),
            ("evaluate_events", evaluate_events),
        ):
            if name in sig.parameters:
                kwargs[name] = value
        artifacts = model.predict_rollout_artifacts(initial_states, actions, disturbances, **kwargs)
        event_preds = artifacts.event_preds
        event_probs = artifacts.event_probs
        if evaluate_events is not None and artifacts.states is not None:
            if event_preds is None:
                event_preds = np.asarray(evaluate_events(artifacts.states), dtype=bool)
            if event_probs is None and artifacts.state_samples is not None:
                member_votes = [
                    np.asarray(evaluate_events(artifacts.state_samples[idx]), dtype=float)
                    for idx in range(artifacts.state_samples.shape[0])
                ]
                event_probs = np.mean(np.stack(member_votes, axis=0), axis=0)
        return RolloutArtifacts(
            states=artifacts.states,
            state_samples=artifacts.state_samples,
            latents=artifacts.latents,
            latent_samples=artifacts.latent_samples,
            latents_aligned=artifacts.latents_aligned,
            event_probs=event_probs,
            event_preds=event_preds,
        )

    members = getattr(model, "members", None)
    state_samples: np.ndarray | None = None
    if members:
        member_preds = [
            predict_rollouts_compat(member, initial_states, actions, disturbances, history=history, project=project)
            for member in members
        ]
        states = np.mean(np.stack(member_preds, axis=0), axis=0)
        if n_samples > 0:
            selected = [member_preds[index % len(member_preds)] for index in range(int(n_samples))]
            state_samples = np.stack(selected, axis=0)
    else:
        states = predict_rollouts_compat(model, initial_states, actions, disturbances, history=history, project=project)
        if getattr(model, "supports_epistemic_sampling", False) and n_samples > 0:
            sampled = np.stack(
                [
                    model.predict_rollout_samples(
                        initial_states[idx], actions[idx], disturbances[idx], int(n_samples)
                    )
                    for idx in range(initial_states.shape[0])
                ],
                axis=1,
            )
            if project is not None:
                for step in range(actions.shape[1]):
                    for sample_idx in range(sampled.shape[0]):
                        sampled[sample_idx, :, step + 1, :] = np.asarray(
                            project(step, sampled[sample_idx, :, step + 1, :]), dtype=float
                        )
            state_samples = sampled

    event_preds = None
    event_probs = None
    if evaluate_events is not None:
        event_preds = np.asarray(evaluate_events(states), dtype=bool)
        if state_samples is not None:
            member_votes = [
                np.asarray(evaluate_events(state_samples[idx]), dtype=float)
                for idx in range(state_samples.shape[0])
            ]
            event_probs = np.mean(np.stack(member_votes, axis=0), axis=0)
    return RolloutArtifacts(
        states=states,
        state_samples=state_samples,
        latents=None,
        latent_samples=None,
        latents_aligned=True,
        event_probs=event_probs,
        event_preds=event_preds,
    )


def validation_rmse(model, batch: TrajectoryBatch, projection_factory=None) -> float:
    """Mean per-scenario RMSE of free-running rollouts on ``batch``.

    ``projection_factory(disturbances)`` returns the ``project`` hook for those
    disturbances, such as the BSM1 flow assignment. Without it nothing is projected.
    """
    project = None if projection_factory is None else projection_factory(batch.disturbances)
    predicted = predict_rollouts_compat(
        model,
        batch.states[:, 0, :],
        batch.actions,
        batch.disturbances,
        history=batch.measured_history,
        project=project,
    )
    return float(np.sqrt(np.mean((predicted - batch.states) ** 2, axis=(1, 2))).mean())


class EarlyStopping:
    """Keep the best snapshot and stop after ``patience`` checks without improvement."""

    def __init__(self, patience: int) -> None:
        if patience < 1:
            raise ValueError("patience must be at least 1")
        self.patience = int(patience)
        self.best_score = float("inf")
        self.best_epoch = 0
        self.best_state = None
        self.misses = 0
        self.curve: list[tuple[int, float]] = []

    def update(self, epoch: int, score: float, snapshot) -> bool:
        """Record a check at ``epoch``. Returns True when training should stop."""
        self.curve.append((int(epoch), float(score)))
        if score < self.best_score:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.best_state = snapshot()
            self.misses = 0
        else:
            self.misses += 1
        return self.misses >= self.patience
