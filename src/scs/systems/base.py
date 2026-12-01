from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SafetySystem(Protocol):
    """Optional protocol for systems emitting native safety/event labels."""

    system_id: str
    state_dim: int
    action_dim: int
    disturbance_dim: int
    event_names: tuple[str, ...]
    has_full_state_invariants: bool
    physical_state_mask: np.ndarray | None

    def evaluate_events(self, states: np.ndarray) -> np.ndarray:
        """Return trajectory-level boolean event flags with shape ``(batch, n_events)``."""

    def evaluate_step_events(self, states: np.ndarray) -> np.ndarray:
        """Return step-level boolean event flags with shape ``(batch, horizon + 1, n_events)``."""


class DynamicalSystem(Protocol):
    """Protocol for open-loop dynamical systems.

    Shape conventions:
    - state: ``(state_dim,)``
    - action: ``(action_dim,)``
    - disturbance: ``(disturbance_dim,)``
    - rollout states: ``(horizon + 1, state_dim)``
    - rollout actions: ``(horizon, action_dim)``
    - rollout disturbances: ``(horizon, disturbance_dim)``
    """

    system_id: str
    state_dim: int
    action_dim: int
    disturbance_dim: int

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Return an initial state with shape ``(state_dim,)``."""

    def step(
        self,
        state: np.ndarray,
        action: np.ndarray,
        disturbance: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Return the repaired next state with shape ``(state_dim,)``."""

    def rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Return states with shape ``(horizon + 1, state_dim)``."""

    def invariant_residual(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Return per-step invariant residuals with shape ``(horizon,)``."""

    def repair_amount(self, raw_states: np.ndarray, repaired_states: np.ndarray) -> float:
        """Return a nonnegative scalar repair magnitude."""


@dataclass(frozen=True)
class TrajectoryBatch:
    """Batch of open-loop trajectories.

    Shape conventions:
    - ``states``: ``(n_trajectories, horizon + 1, state_dim)``
    - ``actions``: ``(n_trajectories, horizon, action_dim)``
    - ``disturbances``: ``(n_trajectories, horizon, disturbance_dim)``
    - ``scenario_type``: one label per trajectory
    - ``measured_history``: optional ``(n, window, n_measured)`` window of measured variables available before the rollout
    """

    states: np.ndarray
    actions: np.ndarray
    disturbances: np.ndarray
    scenario_type: list[str]
    split: str
    system_id: str
    measured_history: np.ndarray | None = None
    event_labels: np.ndarray | None = None
    event_names: tuple[str, ...] | None = None
    step_events: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.states.ndim != 3:
            raise ValueError("states must have shape (n, horizon + 1, state_dim)")
        if self.actions.ndim != 3:
            raise ValueError("actions must have shape (n, horizon, action_dim)")
        if self.disturbances.ndim != 3:
            raise ValueError("disturbances must have shape (n, horizon, disturbance_dim)")
        n, state_horizon, _ = self.states.shape
        n_actions, action_horizon, _ = self.actions.shape
        n_disturbances, disturbance_horizon, _ = self.disturbances.shape
        if n_actions != n or n_disturbances != n:
            raise ValueError("states, actions, and disturbances must have the same batch size")
        if action_horizon != state_horizon - 1:
            raise ValueError("actions horizon must be one less than states horizon")
        if disturbance_horizon != action_horizon:
            raise ValueError("disturbances horizon must match actions horizon")
        if len(self.scenario_type) != n:
            raise ValueError("scenario_type must contain one label per trajectory")
        if self.measured_history is not None:
            history = np.asarray(self.measured_history, dtype=float)
            object.__setattr__(self, "measured_history", history)
            if history.ndim != 3 or history.shape[0] != n or history.shape[1] < 1 or history.shape[2] < 1:
                raise ValueError("measured_history must have shape (n, window, n_measured)")
            if not np.isfinite(history).all():
                raise ValueError("measured_history contains non-finite values")
        n_events: int | None = None
        if self.event_labels is not None:
            labels = np.asarray(self.event_labels, dtype=bool)
            object.__setattr__(self, "event_labels", labels)
            if labels.ndim != 2 or labels.shape[0] != n or labels.shape[1] < 1:
                raise ValueError("event_labels must have shape (n, n_events)")
            n_events = int(labels.shape[1])
        if self.step_events is not None:
            steps = np.asarray(self.step_events, dtype=bool)
            object.__setattr__(self, "step_events", steps)
            if steps.ndim != 3 or steps.shape[0] != n or steps.shape[1] != state_horizon or steps.shape[2] < 1:
                raise ValueError("step_events must have shape (n, horizon + 1, n_events)")
            if n_events is not None and steps.shape[2] != n_events:
                raise ValueError("step_events event count must match event_labels")
            n_events = int(steps.shape[2])
        if self.event_names is not None:
            names = tuple(str(name) for name in self.event_names)
            object.__setattr__(self, "event_names", names)
            if not names or any(not name for name in names):
                raise ValueError("event_names must contain non-empty strings")
            if n_events is not None and len(names) != n_events:
                raise ValueError("event_names length must match event_labels/step_events")
        if not np.isfinite(self.states).all():
            raise ValueError("states contain non-finite values")
        if not np.isfinite(self.actions).all():
            raise ValueError("actions contain non-finite values")
        if not np.isfinite(self.disturbances).all():
            raise ValueError("disturbances contain non-finite values")

    @property
    def n_trajectories(self) -> int:
        return int(self.states.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[1])

