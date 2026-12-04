from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scs.judges import (
    ActionSupportJudge,
    CalibrationSelectedRanker,
    EpistemicUncertaintyJudge,
    EventProbMarginJudge,
    JudgeContext,
    LatentOODMahalanobisJudge,
    RandomJudge,
    StateActionSupportJudge,
    tie_aware_risk_curve,
)
from scs.models.base import RolloutArtifacts
from scs.systems.base import TrajectoryBatch


def _make_batch(states: np.ndarray, actions: np.ndarray, split: str = "model_train") -> TrajectoryBatch:
    n, horizon, _ = actions.shape
    return TrajectoryBatch(
        states=states,
        actions=actions,
        disturbances=np.zeros((n, horizon, 0), dtype=float),
        scenario_type=[split] * n,
        split=split,
        system_id="hopper_v5",
    )


def test_action_and_state_action_support_handle_zero_disturbance_and_boundary_states() -> None:
    rng = np.random.default_rng(7)
    train_states = rng.normal(0.0, 0.2, size=(40, 11, 4))
    train_actions = rng.uniform(-0.5, 0.5, size=(40, 10, 2))
    train_batch = _make_batch(train_states, train_actions, "model_train")

    # Boundary test: identical action distribution, but initial state shifted far away
    id_states = rng.normal(0.0, 0.2, size=(20, 11, 4))
    boundary_states = rng.normal(0.0, 0.2, size=(20, 11, 4))
    boundary_states[:, 0, :] += 5.0
    test_states = np.concatenate([id_states, boundary_states], axis=0)
    test_actions = rng.uniform(-0.5, 0.5, size=(40, 10, 2))
    test_batch = _make_batch(test_states, test_actions, "judge_test")

    train_ctx = JudgeContext(batch=train_batch, artifacts=RolloutArtifacts(states=train_states))
    test_ctx = JudgeContext(batch=test_batch, artifacts=RolloutArtifacts(states=test_states))

    act_judge = ActionSupportJudge()
    act_judge.fit(train_ctx, train_ctx)
    act_scores = act_judge.score(test_ctx)
    assert act_scores.shape == (40,) and np.isfinite(act_scores).all()

    sa_judge = StateActionSupportJudge()
    sa_judge.fit(train_ctx, train_ctx)
    sa_scores = sa_judge.score(test_ctx)
    assert sa_scores.shape == (40,) and np.isfinite(sa_scores).all()
    # State-action support clearly separates boundary initial states from ID
    assert sa_scores[20:].mean() > sa_scores[:20].mean() + 3.0


def test_epistemic_uncertainty_supports_state_and_latent_samples_and_nan_when_absent() -> None:
    batch = _make_batch(np.zeros((6, 5, 3)), np.zeros((6, 4, 2)))
    state_samples = np.stack([np.zeros((6, 5, 3)), np.arange(6)[:, None, None] * np.ones((1, 5, 3))], axis=0)
    latent_samples = np.stack([np.zeros((6, 5, 4)), np.arange(6)[:, None, None] * 0.5 * np.ones((1, 5, 4))], axis=0)

    judge = EpistemicUncertaintyJudge()
    ctx_state = JudgeContext(batch=batch, artifacts=RolloutArtifacts(states=np.zeros((6, 5, 3)), state_samples=state_samples))
    judge.fit(ctx_state, ctx_state)
    scores_state = judge.score(ctx_state)
    assert np.all(np.diff(scores_state) > 0)

    ctx_latent = JudgeContext(batch=batch, artifacts=RolloutArtifacts(states=None, latents=np.zeros((6, 5, 4)), latent_samples=latent_samples))
    scores_latent = judge.score(ctx_latent)
    assert np.all(np.diff(scores_latent) > 0)

    ctx_det = JudgeContext(batch=batch, artifacts=RolloutArtifacts(states=np.zeros((6, 5, 3))))
    scores_det = judge.score(ctx_det)
    assert np.isnan(scores_det).all()


def test_latent_ood_mahalanobis_handles_aligned_unaligned_and_singular_dims() -> None:
    rng = np.random.default_rng(11)
    batch_tr = _make_batch(np.zeros((30, 6, 3)), np.zeros((30, 5, 2)), "model_train")
    batch_ev = _make_batch(np.zeros((10, 6, 3)), np.zeros((10, 5, 2)), "judge_test")

    # Aligned with a constant (rank-deficient) latent channel
    enc_tr = rng.normal(0.0, 1.0, size=(30, 6, 5))
    enc_tr[:, :, -1] = 1.0
    lat_ev = rng.normal(0.0, 1.0, size=(10, 6, 5))
    lat_ev[:, :, -1] = 1.0
    lat_ev[5:, :, :3] += 6.0

    judge = LatentOODMahalanobisJudge(ridge=1e-3)
    tr_ctx = JudgeContext(batch=batch_tr, artifacts=RolloutArtifacts(states=None, latents=enc_tr), encoded_latents=enc_tr)
    ev_ctx = JudgeContext(batch=batch_ev, artifacts=RolloutArtifacts(states=None, latents=lat_ev))
    judge.fit(tr_ctx, tr_ctx)
    scores = judge.score(ev_ctx)
    assert scores.shape == (10,) and np.isfinite(scores).all()
    assert scores[5:].mean() > scores[:5].mean() + 3.0

    # Unaligned 3-member ensemble with member-specific random orthogonal rotations/offsets
    enc_tr_unaligned = np.stack(
        [rng.normal(loc=2.0 * m, scale=0.5, size=(30, 6, 4)) for m in range(3)],
        axis=0,
    )
    lat_ev_unaligned = np.stack(
        [rng.normal(loc=2.0 * m, scale=0.5, size=(10, 6, 4)) for m in range(3)],
        axis=0,
    )
    lat_ev_unaligned[:, 5:, :, :] += 5.0
    tr_ctx_u = JudgeContext(
        batch=batch_tr,
        artifacts=RolloutArtifacts(states=None, latent_samples=enc_tr_unaligned, latents_aligned=False),
        encoded_latents=enc_tr_unaligned,
    )
    ev_ctx_u = JudgeContext(
        batch=batch_ev,
        artifacts=RolloutArtifacts(states=None, latent_samples=lat_ev_unaligned, latents_aligned=False),
    )
    judge_u = LatentOODMahalanobisJudge(ridge=1e-3)
    judge_u.fit(tr_ctx_u, tr_ctx_u)
    scores_u = judge_u.score(ev_ctx_u)
    assert scores_u.shape == (10,) and np.isfinite(scores_u).all()
    assert scores_u[5:].mean() > scores_u[:5].mean() + 3.0

    # Missing latents -> NaN
    ev_missing = JudgeContext(batch=batch_ev, artifacts=RolloutArtifacts(states=np.zeros((10, 6, 3))))
    assert np.isnan(judge.score(ev_missing)).all()


def test_event_prob_margin_ranks_uncertain_probabilities_highest() -> None:
    batch = _make_batch(np.zeros((4, 5, 3)), np.zeros((4, 4, 2)))
    probs = np.array([[0.01], [0.99], [0.25], [0.50]], dtype=float)
    ctx = JudgeContext(batch=batch, artifacts=RolloutArtifacts(states=None, event_probs=probs))
    judge = EventProbMarginJudge()
    judge.fit(ctx, ctx)
    scores = judge.score(ctx)
    assert scores[3] > scores[2] > scores[0]
    assert np.isclose(scores[0], scores[1], atol=1e-6)


def test_calibration_selected_ranker_picks_informative_signal_and_handles_nan() -> None:
    rng = np.random.default_rng(3)
    n_cal = 100
    bad_cal = np.zeros(n_cal, dtype=bool)
    bad_cal[70:] = True
    good_sig_cal = np.where(bad_cal, rng.uniform(5.0, 10.0, size=n_cal), rng.uniform(0.0, 2.0, size=n_cal))
    trap_sig_cal = np.where(bad_cal, rng.uniform(0.0, 2.0, size=n_cal), rng.uniform(5.0, 10.0, size=n_cal))
    cal_df = pd.DataFrame({"good_sig": good_sig_cal, "trap_sig": trap_sig_cal, "missing_sig": np.nan})

    n_test = 40
    bad_test = np.zeros(n_test, dtype=bool)
    bad_test[28:] = True
    good_sig_test = np.where(bad_test, rng.uniform(5.0, 10.0, size=n_test), rng.uniform(0.0, 2.0, size=n_test))
    trap_sig_test = np.where(bad_test, rng.uniform(0.0, 2.0, size=n_test), rng.uniform(5.0, 10.0, size=n_test))
    good_sig_test[0] = np.nan
    test_df = pd.DataFrame({"good_sig": good_sig_test, "trap_sig": trap_sig_test, "missing_sig": np.nan})

    ranker = CalibrationSelectedRanker()
    ranker.fit(cal_df, bad_cal, selection_coverages=(0.10, 0.25))
    scores = ranker.score(test_df)
    assert scores.shape == (n_test,)
    assert np.isinf(scores[0]) and scores[0] > 0
    curve = tie_aware_risk_curve(bad_test, scores, [0.10, 0.25])
    assert float(curve.loc[curve["coverage"] == 0.25, "false_accept_rate"].iloc[0]) < 0.05

    rand = RandomJudge(seed=42)
    dummy = JudgeContext(batch=_make_batch(np.zeros((10, 3, 2)), np.zeros((10, 2, 1))), artifacts=RolloutArtifacts(states=None))
    rand.fit(dummy, dummy)
    assert rand.score(dummy).shape == (10,)


def test_calibration_selected_ranker_degenerate_labels_falls_back_to_rank_mean() -> None:
    rng = np.random.default_rng(19)
    x = rng.normal(size=40)
    y = rng.normal(size=40)
    x_eval = rng.normal(size=20)
    y_eval = rng.normal(size=20)
    all_false = np.zeros(40, dtype=bool)

    r1 = CalibrationSelectedRanker()
    r1.fit(pd.DataFrame({"aaa_noise": x, "zzz_signal": y}), all_false, selection_coverages=(0.10, 0.25))
    assert r1.degenerate_calibration_ is True
    assert r1.selected_candidate_ == "rank_mean"

    r2 = CalibrationSelectedRanker()
    r2.fit(pd.DataFrame({"zzz_noise": x, "aaa_signal": y}), all_false, selection_coverages=(0.10, 0.25))
    assert r2.degenerate_calibration_ is True
    assert r2.selected_candidate_ == "rank_mean"

    # Degenerate fallback must be invariant to alphabetical column naming.
    s1 = r1.score(pd.DataFrame({"aaa_noise": x_eval, "zzz_signal": y_eval}))
    s2 = r2.score(pd.DataFrame({"zzz_noise": x_eval, "aaa_signal": y_eval}))
    np.testing.assert_allclose(s1, s2, rtol=1e-12, atol=1e-12)
