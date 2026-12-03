from __future__ import annotations

import numpy as np

from scs.judges.base import JudgeContext


class RandomJudge:
    """Seeded uniform random risk baseline."""

    judge_id = "random_baseline"

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)

    def fit(self, train_ctx: JudgeContext, cal_ctx: JudgeContext) -> None:
        del train_ctx, cal_ctx

    def score(self, eval_ctx: JudgeContext) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.random(eval_ctx.batch.n_trajectories)


class ActionSupportJudge:
    """Standardized Euclidean distance over ``[actions, disturbances]``."""

    judge_id = "support_only"

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    @staticmethod
    def _features(ctx: JudgeContext) -> np.ndarray:
        if ctx.batch.disturbances.shape[-1] == 0:
            return np.asarray(ctx.batch.actions, dtype=float)
        return np.concatenate([ctx.batch.actions, ctx.batch.disturbances], axis=-1).astype(float)

    def fit(self, train_ctx: JudgeContext, cal_ctx: JudgeContext) -> None:
        del cal_ctx
        feats = self._features(train_ctx)
        flat = feats.reshape(-1, feats.shape[-1])
        self.mean_ = np.mean(flat, axis=0)
        self.std_ = np.maximum(np.std(flat, axis=0), 1e-6)

    def score(self, eval_ctx: JudgeContext) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ActionSupportJudge must be fit before scoring")
        feats = self._features(eval_ctx)
        z = (feats - self.mean_) / self.std_
        return np.mean(np.linalg.norm(z, axis=-1), axis=1)


class StateActionSupportJudge:
    """Standardized distance over initial state and trajectory action/disturbance summaries."""

    judge_id = "state_action_support"

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    @staticmethod
    def _summary(ctx: JudgeContext) -> np.ndarray:
        s0 = np.asarray(ctx.batch.states[:, 0, :], dtype=float)
        act = np.asarray(ctx.batch.actions, dtype=float)
        parts = [
            s0,
            np.mean(act, axis=1),
            np.std(act, axis=1),
            np.max(np.abs(act), axis=1),
        ]
        if ctx.batch.disturbances.shape[-1] > 0:
            dist = np.asarray(ctx.batch.disturbances, dtype=float)
            parts.extend([np.mean(dist, axis=1), np.std(dist, axis=1)])
        return np.concatenate(parts, axis=-1)

    def fit(self, train_ctx: JudgeContext, cal_ctx: JudgeContext) -> None:
        del cal_ctx
        feats = self._summary(train_ctx)
        self.mean_ = np.mean(feats, axis=0)
        self.std_ = np.maximum(np.std(feats, axis=0), 1e-6)

    def score(self, eval_ctx: JudgeContext) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StateActionSupportJudge must be fit before scoring")
        feats = self._summary(eval_ctx)
        z = (feats - self.mean_) / self.std_
        return np.linalg.norm(z, axis=-1)


class EpistemicUncertaintyJudge:
    """Native epistemic spread across ``state_samples`` (reconstructive) or ``latent_samples`` (JEPA)."""

    judge_id = "uncertainty_only"

    def fit(self, train_ctx: JudgeContext, cal_ctx: JudgeContext) -> None:
        del train_ctx, cal_ctx

    def score(self, eval_ctx: JudgeContext) -> np.ndarray:
        n = eval_ctx.batch.n_trajectories
        if eval_ctx.artifacts.state_samples is not None:
            samples = np.asarray(eval_ctx.artifacts.state_samples, dtype=float)
            if eval_ctx.state_scale is not None:
                active, std = eval_ctx.state_scale
                samples = samples[..., active] / std
            return np.mean(np.std(samples, axis=0), axis=(1, 2))
        if eval_ctx.artifacts.latent_samples is not None and eval_ctx.artifacts.latents_aligned:
            samples = np.asarray(eval_ctx.artifacts.latent_samples, dtype=float)
            return np.mean(np.std(samples, axis=0), axis=(1, 2))
        return np.full(n, np.nan, dtype=float)


class LatentOODMahalanobisJudge:
    """Regularized Mahalanobis OOD distance from imagined latents to encoded ``model_train`` latents.

    Handles both aligned latent spaces (``latents_aligned=True``, encoded shape ``(n, H+1, D)``)
    and unaligned member ensembles (``latents_aligned=False``, encoded shape ``(M, n, H+1, D)``,
    scoring per member and averaging the ``M`` scalar distances).
    """

    judge_id = "latent_ood_mahalanobis"

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = float(ridge)
        self.aligned_: bool = True
        self.stats_: list[tuple[np.ndarray, np.ndarray]] = []

    def _fit_gaussian(self, latents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = np.asarray(latents, dtype=float).reshape(-1, latents.shape[-1])
        mean = np.mean(flat, axis=0)
        centered = flat - mean
        cov = (centered.T @ centered) / max(len(flat) - 1, 1)
        reg_cov = cov + self.ridge * np.eye(cov.shape[0], dtype=float)
        precision = np.linalg.inv(reg_cov)
        return mean, precision

    @staticmethod
    def _mahalanobis(latents: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
        diff = np.asarray(latents, dtype=float) - mean
        quad = np.einsum("...i,ij,...j->...", diff, precision, diff)
        dist = np.sqrt(np.maximum(quad, 0.0))
        return np.mean(dist, axis=1)

    def fit(self, train_ctx: JudgeContext, cal_ctx: JudgeContext) -> None:
        del cal_ctx
        self.stats_ = []
        encoded = train_ctx.encoded_latents
        if encoded is None:
            return
        arr = np.asarray(encoded, dtype=float)
        if arr.ndim == 3:
            self.aligned_ = True
            self.stats_ = [self._fit_gaussian(arr)]
        elif arr.ndim == 4:
            self.aligned_ = False
            self.stats_ = [self._fit_gaussian(arr[m]) for m in range(arr.shape[0])]
        else:
            raise ValueError("encoded_latents must have shape (n, H+1, D) or (M, n, H+1, D)")

    def score(self, eval_ctx: JudgeContext) -> np.ndarray:
        n = eval_ctx.batch.n_trajectories
        if not self.stats_:
            return np.full(n, np.nan, dtype=float)
        if self.aligned_:
            if eval_ctx.artifacts.latents is None:
                return np.full(n, np.nan, dtype=float)
            mean, precision = self.stats_[0]
            return self._mahalanobis(eval_ctx.artifacts.latents, mean, precision)
        if eval_ctx.artifacts.latent_samples is None:
            return np.full(n, np.nan, dtype=float)
        samples = np.asarray(eval_ctx.artifacts.latent_samples, dtype=float)
        if samples.shape[0] != len(self.stats_):
            raise ValueError("latent_samples member count does not match fitted encoded_latents")
        member_scores = [
            self._mahalanobis(samples[m], mean, precision)
            for m, (mean, precision) in enumerate(self.stats_)
        ]
        return np.mean(np.stack(member_scores, axis=0), axis=0)


class EventProbMarginJudge:
    """Binary entropy of predicted event probabilities (highest risk at p=0.5)."""

    judge_id = "event_prob_margin"

    def fit(self, train_ctx: JudgeContext, cal_ctx: JudgeContext) -> None:
        del train_ctx, cal_ctx

    def score(self, eval_ctx: JudgeContext) -> np.ndarray:
        n = eval_ctx.batch.n_trajectories
        if eval_ctx.artifacts.event_probs is None:
            return np.full(n, np.nan, dtype=float)
        probs = np.clip(np.asarray(eval_ctx.artifacts.event_probs, dtype=float), 1e-7, 1.0 - 1e-7)
        entropy = -(probs * np.log(probs) + (1.0 - probs) * np.log(1.0 - probs))
        return np.max(entropy, axis=1)
