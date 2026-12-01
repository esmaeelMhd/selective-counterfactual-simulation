from __future__ import annotations

from pathlib import Path

import numpy as np

from scs.systems.base import TrajectoryBatch


def save_batch(batch: TrajectoryBatch, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "states": batch.states,
        "actions": batch.actions,
        "disturbances": batch.disturbances,
        "scenario_type": np.asarray(batch.scenario_type, dtype=str),
        "split": np.asarray(batch.split),
        "system_id": np.asarray(batch.system_id),
    }
    if batch.measured_history is not None:
        payload["measured_history"] = batch.measured_history
    if batch.event_labels is not None:
        payload["event_labels"] = batch.event_labels
    if batch.event_names is not None:
        payload["event_names"] = np.asarray(batch.event_names, dtype=str)
    if batch.step_events is not None:
        payload["step_events"] = batch.step_events
    np.savez_compressed(target, **payload)


def load_batch(path: str | Path) -> TrajectoryBatch:
    data = np.load(Path(path), allow_pickle=False)
    history = np.asarray(data["measured_history"], dtype=float) if "measured_history" in data.files else None
    event_labels = np.asarray(data["event_labels"], dtype=bool) if "event_labels" in data.files else None
    event_names = (
        tuple(str(value) for value in data["event_names"].tolist()) if "event_names" in data.files else None
    )
    step_events = np.asarray(data["step_events"], dtype=bool) if "step_events" in data.files else None
    return TrajectoryBatch(
        states=np.asarray(data["states"], dtype=float),
        actions=np.asarray(data["actions"], dtype=float),
        disturbances=np.asarray(data["disturbances"], dtype=float),
        scenario_type=[str(value) for value in data["scenario_type"].tolist()],
        split=str(data["split"].tolist()),
        system_id=str(data["system_id"].tolist()),
        measured_history=history,
        event_labels=event_labels,
        event_names=event_names,
        step_events=step_events,
    )


def save_dataset(dataset: dict[str, TrajectoryBatch], directory: str | Path) -> None:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    for split, batch in dataset.items():
        save_batch(batch, target / f"{split}.npz")


def load_dataset(directory: str | Path) -> dict[str, TrajectoryBatch]:
    source = Path(directory)
    return {path.stem: load_batch(path) for path in sorted(source.glob("*.npz"))}

