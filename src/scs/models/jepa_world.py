"""Minimal non-reconstructive Latent JEPA world model with frozen-encoder safety readout head."""

from __future__ import annotations

import copy

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from scs.models.base import (
    EarlyStopping,
    RolloutArtifacts,
    subset_batch,
    validate_history,
    validate_rollout_batch,
)
from scs.systems.base import TrajectoryBatch


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("LatentJEPAModel requires optional extra: pip install -e '.[learned]'") from exc
    return torch, nn, F


def scale_invariant_latent_loss(pred, target):
    """Relative latent MSE normalized by target variance so early stopping ignores embedding scale growth."""
    torch, _nn, F = _require_torch()
    mse = F.mse_loss(pred, target)
    denom = target.var(unbiased=False) + 1e-4
    return mse / denom


class LatentJEPAModel:
    """Non-reconstructive latent JEPA predictor ensemble + frozen-encoder safety probe.

    Emits ``states=None`` (no state decoder), ``latents`` / ``latent_samples`` (``latents_aligned=True``),
    and ``event_probs`` / ``event_preds`` calibrated strictly on an internal ``model_train`` validation tail.
    """

    model_id = "jepa_latent"
    supports_epistemic_sampling = True

    def __init__(
        self,
        random_state: int = 0,
        n_members: int = 5,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        epochs: int = 80,
        probe_epochs: int = 60,
        learning_rate: float = 2e-3,
        probe_lr: float = 3e-3,
        ema_decay: float = 0.96,
        var_weight: float = 1.0,
        cov_weight: float = 0.1,
        rollout_horizon: int = 10,
        windows_per_epoch: int = 3,
        batch_size: int = 32,
        validation_fraction: float = 0.15,
        check_every: int = 5,
        patience: int = 5,
    ) -> None:
        if n_members < 2:
            raise ValueError("jepa_latent requires at least 2 predictor members")
        self.random_state = int(random_state)
        self.n_members = int(n_members)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.probe_epochs = int(probe_epochs)
        self.learning_rate = float(learning_rate)
        self.probe_lr = float(probe_lr)
        self.ema_decay = float(ema_decay)
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.rollout_horizon = int(rollout_horizon)
        self.windows_per_epoch = max(1, int(windows_per_epoch))
        self.batch_size = int(batch_size)
        self.validation_fraction = float(validation_fraction)
        self.check_every = int(check_every)
        self.patience = int(patience)

        self.encoder_ = None
        self.predictors_ = None
        self.probe_ = None
        self.state_mean_: np.ndarray | None = None
        self.state_std_: np.ndarray | None = None
        self.control_mean_: np.ndarray | None = None
        self.control_std_: np.ndarray | None = None
        self.n_events_: int = 0
        self.calibrators_: list[object] = []
        self.thresholds_: np.ndarray | None = None
        self.selected_epochs_: int | None = None

    @staticmethod
    def _combine_controls(actions: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
        if disturbances.shape[-1] == 0:
            return np.asarray(actions, dtype=np.float32)
        return np.concatenate([actions, disturbances], axis=-1).astype(np.float32)

    @staticmethod
    def _vicreg_reg(z, var_weight: float, cov_weight: float):
        torch, _nn, F = _require_torch()
        flat = z.reshape(-1, z.shape[-1])
        std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-4)
        var_loss = torch.mean(F.relu(1.0 - std))
        centered = flat - flat.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / max(flat.shape[0] - 1, 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag**2).sum() / flat.shape[-1]
        return var_weight * var_loss + cov_weight * cov_loss

    def _build_networks(self, state_dim: int, control_dim: int, n_events: int):
        _torch, nn, _F = _require_torch()
        encoder = nn.Sequential(
            nn.Linear(state_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )
        predictors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.latent_dim + control_dim, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.latent_dim),
                )
                for _ in range(self.n_members)
            ]
        )
        probe = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, n_events),
        )
        return encoder, predictors, probe

    def _rollout_latents_torch(self, s0_norm, u_norm):
        torch, _nn, _F = _require_torch()
        batch_size, horizon, _ = u_norm.shape
        z0 = self.encoder_(s0_norm)
        member_trajs = []
        for m in range(self.n_members):
            z_cur = z0
            steps = [z0]
            for step in range(horizon):
                delta = self.predictors_[m](torch.cat([z_cur, u_norm[:, step, :]], dim=-1))
                z_cur = z_cur + delta
                steps.append(z_cur)
            member_trajs.append(torch.stack(steps, dim=1))
        return torch.stack(member_trajs, dim=0)  # (M, B, H+1, D)

    def _raw_traj_event_scores(self, latent_samples_t) -> np.ndarray:
        torch, _nn, _F = _require_torch()
        with torch.no_grad():
            # Evaluate safety head on t in [1, H] for every ensemble member, then average member max-probs
            logits = self.probe_(latent_samples_t[:, :, 1:, :])  # (M, B, H, E)
            step_probs = torch.sigmoid(logits)
            member_traj_probs = torch.max(step_probs, dim=2).values  # (M, B, E)
            return torch.mean(member_traj_probs, dim=0).numpy().astype(float)

    def fit(self, train: TrajectoryBatch) -> None:
        torch, nn, F = _require_torch()
        if train.step_events is None or train.event_labels is None:
            raise ValueError("LatentJEPAModel requires train.step_events and train.event_labels")
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        n_total = train.n_trajectories
        n_val = max(4, int(round(n_total * self.validation_fraction)))
        if n_total - n_val < 6:
            fit_batch = train
            val_batch = train
        else:
            fit_batch = subset_batch(train, slice(0, n_total - n_val))
            val_batch = subset_batch(train, slice(n_total - n_val, n_total))

        states_np = np.asarray(fit_batch.states, dtype=np.float32)
        controls_np = self._combine_controls(fit_batch.actions, fit_batch.disturbances)
        self.state_mean_ = states_np.mean(axis=(0, 1))
        self.state_std_ = np.maximum(states_np.std(axis=(0, 1)), 1e-5)
        self.control_mean_ = controls_np.mean(axis=(0, 1))
        self.control_std_ = np.maximum(controls_np.std(axis=(0, 1)), 1e-5)
        self.n_events_ = int(train.event_labels.shape[1])

        s_fit = torch.tensor((states_np - self.state_mean_) / self.state_std_, dtype=torch.float32)
        u_fit = torch.tensor((controls_np - self.control_mean_) / self.control_std_, dtype=torch.float32)
        s_val = torch.tensor((np.asarray(val_batch.states, dtype=np.float32) - self.state_mean_) / self.state_std_, dtype=torch.float32)
        u_val = torch.tensor((self._combine_controls(val_batch.actions, val_batch.disturbances) - self.control_mean_) / self.control_std_, dtype=torch.float32)

        encoder, predictors, probe = self._build_networks(int(states_np.shape[-1]), int(controls_np.shape[-1]), self.n_events_)
        target_encoder = copy.deepcopy(encoder)
        for p in target_encoder.parameters():
            p.requires_grad = False
        self.encoder_ = encoder
        self.predictors_ = predictors
        self.probe_ = probe

        optimizer = torch.optim.AdamW(
            list(encoder.parameters()) + list(predictors.parameters()),
            lr=self.learning_rate,
            weight_decay=1e-4,
        )
        stopper = EarlyStopping(self.patience)
        n_fit, length, _ = s_fit.shape
        horizon = length - 1
        k_steps = max(1, min(self.rollout_horizon, horizon))
        member_weights = torch.tensor(
            rng.choice([0.2, 1.0, 1.0, 1.0], size=(self.n_members, n_fit)),
            dtype=torch.float32,
        )

        # Phase 1: Self-supervised multi-step JEPA latent prediction + VICReg
        min_early_stop_epoch = min(self.epochs, max(10, self.epochs // 3))
        for epoch in range(self.epochs):
            encoder.train()
            predictors.train()
            for _win_pass in range(self.windows_per_epoch):
                order = rng.permutation(n_fit)
                for start in range(0, n_fit, self.batch_size):
                    idx = order[start : start + self.batch_size]
                    idx_t = torch.tensor(idx, dtype=torch.long)
                    s_b = s_fit[idx_t]
                    u_b = u_fit[idx_t]
                    max_t0 = max(1, horizon - k_steps + 1)
                    t0 = int(rng.integers(0, max_t0))
                    s_win = s_b[:, t0 : t0 + k_steps + 1, :]
                    u_win = u_b[:, t0 : t0 + k_steps, :]

                    optimizer.zero_grad()
                    z_online_all = encoder(s_win)
                    with torch.no_grad():
                        z_target_all = target_encoder(s_win)

                    pred_loss = torch.tensor(0.0, dtype=torch.float32)
                    for m in range(self.n_members):
                        w_m = member_weights[m, idx_t][:, None]
                        z_cur = z_online_all[:, 0, :]
                        m_loss = torch.tensor(0.0, dtype=torch.float32)
                        for step in range(k_steps):
                            z_cur = z_cur + predictors[m](torch.cat([z_cur, u_win[:, step, :]], dim=-1))
                            step_err = F.smooth_l1_loss(z_cur, z_target_all[:, step + 1, :], reduction="none").mean(dim=-1, keepdim=True)
                            m_loss = m_loss + torch.mean(w_m * step_err)
                        pred_loss = pred_loss + m_loss / k_steps
                    pred_loss = pred_loss / self.n_members

                    reg_loss = self._vicreg_reg(z_online_all, self.var_weight, self.cov_weight)
                    loss = pred_loss + reg_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictors.parameters()), 2.0)
                    optimizer.step()

                    with torch.no_grad():
                        for p_on, p_tgt in zip(encoder.parameters(), target_encoder.parameters(), strict=True):
                            p_tgt.data.mul_(self.ema_decay).add_(p_on.data, alpha=1.0 - self.ema_decay)

            if (epoch + 1) >= min_early_stop_epoch and ((epoch + 1) % self.check_every == 0 or epoch + 1 == self.epochs):
                encoder.eval()
                predictors.eval()
                with torch.no_grad():
                    z_val_true = target_encoder(s_val)
                    z_val_roll = self._rollout_latents_torch(s_val[:, 0, :], u_val)
                    z_val_mean = z_val_roll.mean(dim=0)
                    val_pred_err = float(scale_invariant_latent_loss(z_val_mean[:, 1:, :], z_val_true[:, 1:, :]).item())
                    # Penalize collapsed embeddings during early stopping selection
                    val_std = float(encoder(s_val).reshape(-1, self.latent_dim).std(dim=0).mean().item())
                    val_score = val_pred_err + max(0.0, 0.5 - val_std)
                snapshot = lambda: (
                    {k: v.detach().clone() for k, v in encoder.state_dict().items()},
                    {k: v.detach().clone() for k, v in predictors.state_dict().items()},
                )
                if stopper.update(epoch + 1, val_score, snapshot):
                    break

        if stopper.best_state is not None:
            enc_state, pred_state = stopper.best_state
            encoder.load_state_dict(enc_state)
            predictors.load_state_dict(pred_state)
            self.selected_epochs_ = stopper.best_epoch
        else:
            self.selected_epochs_ = self.epochs

        # Freeze encoder & predictors completely before Phase 2 safety readout training
        encoder.eval()
        predictors.eval()
        for p in encoder.parameters():
            p.requires_grad = False
        for p in predictors.parameters():
            p.requires_grad = False

        # Phase 2: Frozen-encoder safety readout head fit strictly on model_train
        with torch.no_grad():
            z_fit_enc = encoder(s_fit).reshape(-1, self.latent_dim)
            z_fit_roll = self._rollout_latents_torch(s_fit[:, 0, :], u_fit).mean(dim=0).reshape(-1, self.latent_dim)
        y_step_np = np.asarray(fit_batch.step_events, dtype=np.float32).reshape(-1, self.n_events_)
        y_step_t = torch.tensor(y_step_np, dtype=torch.float32)
        # Train probe on both encoded and open-loop imagined train latents so readout is robust to rollout latents
        x_probe = torch.cat([z_fit_enc, z_fit_roll], dim=0)
        y_probe = torch.cat([y_step_t, y_step_t], dim=0)
        pos_rate = float(np.clip(y_step_np.mean(), 1e-3, 1.0 - 1e-3))
        pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.clamp(pos_weight, 1.0, 2.5))
        probe_opt = torch.optim.AdamW(probe.parameters(), lr=self.probe_lr, weight_decay=1e-4)

        n_probe = x_probe.shape[0]
        probe_bs = min(256, n_probe)
        for _ in range(self.probe_epochs):
            probe.train()
            perm = rng.permutation(n_probe)
            for start in range(0, n_probe, probe_bs):
                batch_idx = torch.tensor(perm[start : start + probe_bs], dtype=torch.long)
                probe_opt.zero_grad()
                logits = probe(x_probe[batch_idx])
                loss = loss_fn(logits, y_probe[batch_idx])
                loss.backward()
                probe_opt.step()

        probe.eval()
        # Train-val Platt calibration and F1-optimal threshold (strictly inside model_train)
        with torch.no_grad():
            val_latent_samples = self._rollout_latents_torch(s_val[:, 0, :], u_val)
        raw_val_scores = self._raw_traj_event_scores(val_latent_samples)
        val_true = np.asarray(val_batch.event_labels, dtype=int)
        self.calibrators_ = []
        thresholds = np.full(self.n_events_, 0.5, dtype=float)
        for ev_idx in range(self.n_events_):
            col_scores = raw_val_scores[:, ev_idx : ev_idx + 1]
            col_true = val_true[:, ev_idx]
            if 0 < int(col_true.sum()) < len(col_true):
                cal = LogisticRegression(C=2.0, max_iter=200, random_state=self.random_state)
                cal.fit(col_scores, col_true)
                self.calibrators_.append(cal)
                cal_probs = cal.predict_proba(col_scores)[:, 1]
                best_thr = 0.5
                best_metric = -1.0
                for thr in np.linspace(0.15, 0.85, 29):
                    score = float(balanced_accuracy_score(col_true, cal_probs >= thr))
                    if score > best_metric:
                        best_metric = score
                        best_thr = float(thr)
                thresholds[ev_idx] = best_thr
            else:
                self.calibrators_.append(None)
                thresholds[ev_idx] = 0.5
        self.thresholds_ = thresholds

    def encode_trajectories(self, batch: TrajectoryBatch) -> np.ndarray:
        """Return online encoder representations ``E(s_{0:H})`` of shape ``(n, H+1, latent_dim)``."""
        torch, _nn, _F = _require_torch()
        if self.encoder_ is None or self.state_mean_ is None or self.state_std_ is None:
            raise RuntimeError("LatentJEPAModel must be fit before encoding")
        self.encoder_.eval()
        s_norm = (np.asarray(batch.states, dtype=np.float32) - self.state_mean_) / self.state_std_
        with torch.no_grad():
            return self.encoder_(torch.tensor(s_norm, dtype=torch.float32)).numpy().astype(float)

    def predict_rollout_artifacts(
        self,
        initial_states: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
        n_samples: int = 5,
        project=None,
        evaluate_events=None,
    ) -> RolloutArtifacts:
        del project, evaluate_events
        torch, _nn, _F = _require_torch()
        if self.encoder_ is None or self.predictors_ is None or self.probe_ is None or self.thresholds_ is None:
            raise RuntimeError("LatentJEPAModel must be fit before rollout")
        initial_states, actions, disturbances = validate_rollout_batch(initial_states, actions, disturbances)
        validate_history(history, initial_states.shape[0])
        self.encoder_.eval()
        self.predictors_.eval()
        self.probe_.eval()

        s0_norm = torch.tensor(((initial_states - self.state_mean_) / self.state_std_).astype(np.float32))
        controls = self._combine_controls(actions, disturbances)
        u_norm = torch.tensor(((controls - self.control_mean_) / self.control_std_).astype(np.float32))

        with torch.no_grad():
            latent_samples_t = self._rollout_latents_torch(s0_norm, u_norm)
        raw_probs = self._raw_traj_event_scores(latent_samples_t)
        cal_probs = np.empty_like(raw_probs)
        for ev_idx in range(self.n_events_):
            cal = self.calibrators_[ev_idx]
            if cal is None:
                cal_probs[:, ev_idx] = raw_probs[:, ev_idx]
            else:
                cal_probs[:, ev_idx] = cal.predict_proba(raw_probs[:, ev_idx : ev_idx + 1])[:, 1]
        event_preds = (cal_probs >= self.thresholds_[None, :]).astype(bool)

        member_latents = latent_samples_t.numpy().astype(float)
        mean_latents = np.mean(member_latents, axis=0)
        k = int(n_samples) if int(n_samples) > 0 else self.n_members
        sel_latents = np.stack([member_latents[i % self.n_members] for i in range(k)], axis=0)

        return RolloutArtifacts(
            states=None,
            state_samples=None,
            latents=mean_latents,
            latent_samples=sel_latents,
            latents_aligned=True,
            event_probs=cal_probs,
            event_preds=event_preds,
        )
