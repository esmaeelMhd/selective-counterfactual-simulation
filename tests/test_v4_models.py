from __future__ import annotations

import numpy as np
import pytest

from scs.judges import JudgeContext, LatentOODMahalanobisJudge
from scs.models.base import RolloutArtifacts, predict_artifacts_compat
from scs.models.logistic_event import LogisticEventBaseline
from scs.systems.base import TrajectoryBatch


def _synthetic_control_batch(n: int = 48, horizon: int = 12, state_dim: int = 5, action_dim: int = 2, seed: int = 0) -> TrajectoryBatch:
    rng = np.random.default_rng(seed)
    states = np.zeros((n, horizon + 1, state_dim), dtype=float)
    actions = rng.uniform(-0.8, 0.8, size=(n, horizon, action_dim))
    states[:, 0, :] = rng.normal(0.0, 0.4, size=(n, state_dim))
    for t in range(horizon):
        nxt = states[:, t, :].copy()
        nxt[:, 0] = 0.85 * states[:, t, 0] + 0.35 * actions[:, t, 0] + 0.1 * states[:, t, 1]
        nxt[:, 1] = 0.90 * states[:, t, 1] + 0.30 * actions[:, t, 1] - 0.08 * states[:, t, 0]
        nxt[:, 2:] = 0.80 * states[:, t, 2:] + 0.05 * np.sin(states[:, t, :1])
        states[:, t + 1, :] = nxt
    step_events = (np.abs(states[..., 0:1]) > 0.75).astype(bool)
    event_labels = np.any(step_events[:, 1:, :], axis=1)
    return TrajectoryBatch(
        states=states,
        actions=actions,
        disturbances=np.zeros((n, horizon, 0), dtype=float),
        scenario_type=["nominal"] * n,
        split="model_train",
        system_id="synthetic_control",
        event_labels=event_labels,
        event_names=("limit_hit",),
        step_events=step_events,
    )


def test_logistic_event_baseline_runs_without_torch_and_emits_probs() -> None:
    train = _synthetic_control_batch(n=60, seed=0)
    val = _synthetic_control_batch(n=20, seed=1)
    model = LogisticEventBaseline(random_state=0)
    model.fit(train)
    art = predict_artifacts_compat(model, val.states[:, 0, :], val.actions, val.disturbances)
    assert isinstance(art, RolloutArtifacts)
    assert art.states is None
    assert art.event_probs is not None and art.event_probs.shape == (20, 1)
    assert art.event_preds is not None and art.event_preds.shape == (20, 1)
    assert np.all((art.event_probs >= 0.0) & (art.event_probs <= 1.0))


def test_shared_encoder_rssm_ensemble_artifacts_and_latent_ood() -> None:
    pytest.importorskip("torch")
    from scs.models.rssm_v4 import SharedEncoderRSSMEnsemble

    train = _synthetic_control_batch(n=40, horizon=10, seed=0)
    val = _synthetic_control_batch(n=12, horizon=10, seed=2)
    eval_events = lambda states: np.any(np.abs(states[:, 1:, 0:1]) > 0.75, axis=1)

    m1 = SharedEncoderRSSMEnsemble(
        random_state=0,
        n_members=3,
        latent_dim=8,
        hidden_dim=24,
        epochs=8,
        rollout_horizon=4,
    )
    m1.fit(train)
    art1 = predict_artifacts_compat(
        m1, val.states[:, 0, :], val.actions, val.disturbances, n_samples=3, evaluate_events=eval_events
    )
    assert art1.states is not None and art1.states.shape == (12, 11, 5)
    assert art1.state_samples is not None and art1.state_samples.shape == (3, 12, 11, 5)
    assert art1.latents is not None and art1.latents.shape == (12, 11, 8)
    assert art1.latent_samples is not None and art1.latent_samples.shape == (3, 12, 11, 8)
    assert art1.latents_aligned is True
    assert art1.event_probs is not None and art1.event_probs.shape == (12, 1)
    assert art1.event_preds is not None and art1.event_preds.shape == (12, 1)

    # Determinism check
    m2 = SharedEncoderRSSMEnsemble(
        random_state=0,
        n_members=3,
        latent_dim=8,
        hidden_dim=24,
        epochs=8,
        rollout_horizon=4,
    )
    m2.fit(train)
    art2 = predict_artifacts_compat(
        m2, val.states[:, 0, :], val.actions, val.disturbances, n_samples=3, evaluate_events=eval_events
    )
    assert np.allclose(art1.states, art2.states, atol=1e-5)

    # Encoded train latents work directly with LatentOODMahalanobisJudge
    import pickle

    restored = pickle.loads(pickle.dumps(m1))
    assert restored.encode_trajectories(val).shape == (12, 11, 8)
    enc_tr = m1.encode_trajectories(train)
    assert enc_tr.shape == (40, 11, 8)
    judge = LatentOODMahalanobisJudge()
    tr_ctx = JudgeContext(batch=train, artifacts=RolloutArtifacts(states=train.states, latents=enc_tr), encoded_latents=enc_tr)
    ev_ctx = JudgeContext(batch=val, artifacts=art1)
    judge.fit(tr_ctx, tr_ctx)
    scores = judge.score(ev_ctx)
    assert scores.shape == (12,) and np.isfinite(scores).all()


def test_latent_jepa_world_model_non_reconstructive_no_collapse_and_latent_ood() -> None:
    pytest.importorskip("torch")
    from scs.models.jepa_world import LatentJEPAModel

    train = _synthetic_control_batch(n=48, horizon=10, seed=0)
    val = _synthetic_control_batch(n=12, horizon=10, seed=3)

    jepa = LatentJEPAModel(
        random_state=0,
        n_members=3,
        latent_dim=8,
        hidden_dim=24,
        epochs=25,
        probe_epochs=15,
        rollout_horizon=4,
    )
    jepa.fit(train)
    assert jepa.selected_epochs_ is not None and jepa.selected_epochs_ >= 10
    art = predict_artifacts_compat(jepa, val.states[:, 0, :], val.actions, val.disturbances, n_samples=3)
    assert art.states is None
    assert art.latents is not None and art.latents.shape == (12, 11, 8)
    assert art.latent_samples is not None and art.latent_samples.shape == (3, 12, 11, 8)
    assert art.latents_aligned is True
    assert art.event_probs is not None and art.event_probs.shape == (12, 1)
    assert art.event_preds is not None and art.event_preds.shape == (12, 1)
    assert np.all((art.event_probs >= 0.0) & (art.event_probs <= 1.0))

    # Non-collapsed representations on train
    enc_tr = jepa.encode_trajectories(train)
    assert enc_tr.shape == (48, 11, 8)
    per_dim_std = enc_tr.reshape(-1, 8).std(axis=0)
    assert float(np.mean(per_dim_std)) > 0.05

    # Works cleanly with LatentOODMahalanobisJudge and multiprocessing pickle round-trip
    import pickle
    import torch
    from scs.models.jepa_world import scale_invariant_latent_loss

    z_a = torch.randn(4, 5, 8)
    z_b = z_a + 0.1 * torch.randn(4, 5, 8)
    loss_1 = float(scale_invariant_latent_loss(z_b, z_a))
    loss_3 = float(scale_invariant_latent_loss(3.0 * z_b, 3.0 * z_a))
    assert np.isclose(loss_1, loss_3, rtol=1e-2)

    restored_jepa = pickle.loads(pickle.dumps(jepa))
    assert restored_jepa.encode_trajectories(val).shape == (12, 11, 8)
    judge = LatentOODMahalanobisJudge()
    tr_ctx = JudgeContext(batch=train, artifacts=RolloutArtifacts(states=None, latents=enc_tr), encoded_latents=enc_tr)
    ev_ctx = JudgeContext(batch=val, artifacts=art)
    judge.fit(tr_ctx, tr_ctx)
    scores = judge.score(ev_ctx)
    assert scores.shape == (12,) and np.isfinite(scores).all()
