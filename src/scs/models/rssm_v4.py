"""v4 shared-encoder latent generative RSSM ensemble with pure latent imagination."""

from __future__ import annotations

import numpy as np

from scs.models.base import (
    EarlyStopping,
    RolloutArtifacts,
    subset_batch,
    validate_history,
    validate_rollout_batch,
    validate_rollout_inputs,
)
from scs.systems.base import TrajectoryBatch


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError("SharedEncoderRSSMEnsemble requires optional extra: pip install -e '.[learned]'") from exc
    return torch, nn


class SharedEncoderRSSMEnsemble:
    """Shared encoder/decoder RSSM with an M-member pure-latent-imagination transition ensemble.

    Leaves frozen v3 ``RecurrentWorldModel`` untouched while giving v4 an aligned latent space
    (``latents_aligned=True``) that structurally mirrors ``LatentJEPAModel``.
    """

    model_id = "rssm_v4_ensemble"
    supports_epistemic_sampling = True

    def __init__(
        self,
        random_state: int = 0,
        n_members: int = 5,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        epochs: int = 60,
        learning_rate: float = 2e-3,
        kl_weight: float = 1e-3,
        latent_consistency_weight: float = 0.5,
        rollout_horizon: int = 8,
        batch_size: int = 32,
        validation_fraction: float = 0.15,
        check_every: int = 5,
        patience: int = 4,
    ) -> None:
        if n_members < 2:
            raise ValueError("rssm_v4_ensemble requires at least 2 dynamics members")
        self.random_state = int(random_state)
        self.n_members = int(n_members)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.kl_weight = float(kl_weight)
        self.latent_consistency_weight = float(latent_consistency_weight)
        self.rollout_horizon = int(rollout_horizon)
        self.batch_size = int(batch_size)
        self.validation_fraction = float(validation_fraction)
        self.check_every = int(check_every)
        self.patience = int(patience)

        self.net_ = None
        self.state_mean_: np.ndarray | None = None
        self.state_std_: np.ndarray | None = None
        self.control_mean_: np.ndarray | None = None
        self.control_std_: np.ndarray | None = None
        self.selected_epochs_: int | None = None

    @staticmethod
    def _combine_controls(actions: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
        if disturbances.shape[-1] == 0:
            return np.asarray(actions, dtype=np.float32)
        return np.concatenate([actions, disturbances], axis=-1).astype(np.float32)

    def _build_module(self, state_dim: int, control_dim: int):
        torch, nn = _require_torch()

        class _RSSMEnsembleNet(nn.Module):
            def __init__(self, s_dim: int, u_dim: int, z_dim: int, h_dim: int, members: int) -> None:
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(s_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.SiLU(),
                    nn.Linear(h_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.SiLU(),
                    nn.Linear(h_dim, 2 * z_dim),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(z_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.SiLU(),
                    nn.Linear(h_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.SiLU(),
                    nn.Linear(h_dim, s_dim),
                )
                self.transitions = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(z_dim + u_dim, h_dim),
                            nn.LayerNorm(h_dim),
                            nn.SiLU(),
                            nn.Linear(h_dim, h_dim),
                            nn.LayerNorm(h_dim),
                            nn.SiLU(),
                            nn.Linear(h_dim, z_dim),
                        )
                        for _ in range(members)
                    ]
                )
                self.z_dim = z_dim

            def encode_params(self, states):
                out = self.encoder(states)
                mean, log_std = torch.chunk(out, 2, dim=-1)
                log_std = torch.clamp(log_std, -4.0, 1.0)
                return mean, log_std

            def step_member(self, member_idx: int, z, u):
                delta = self.transitions[member_idx](torch.cat([z, u], dim=-1))
                return z + delta

        return _RSSMEnsembleNet(state_dim, control_dim, self.latent_dim, self.hidden_dim, self.n_members)

    def fit(self, train: TrajectoryBatch) -> None:
        torch, _nn = _require_torch()
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        n_total = train.n_trajectories
        n_val = max(2, int(round(n_total * self.validation_fraction)))
        if n_total - n_val < 4:
            fit_batch = train
            val_batch = None
        else:
            fit_batch = subset_batch(train, slice(0, n_total - n_val))
            val_batch = subset_batch(train, slice(n_total - n_val, n_total))

        states_np = np.asarray(fit_batch.states, dtype=np.float32)
        controls_np = self._combine_controls(fit_batch.actions, fit_batch.disturbances)
        self.state_mean_ = states_np.mean(axis=(0, 1))
        self.state_std_ = np.maximum(states_np.std(axis=(0, 1)), 1e-5)
        self.control_mean_ = controls_np.mean(axis=(0, 1))
        self.control_std_ = np.maximum(controls_np.std(axis=(0, 1)), 1e-5)

        s_norm = torch.tensor((states_np - self.state_mean_) / self.state_std_, dtype=torch.float32)
        u_norm = torch.tensor((controls_np - self.control_mean_) / self.control_std_, dtype=torch.float32)

        net = self._build_module(int(states_np.shape[-1]), int(controls_np.shape[-1]))
        self.net_ = net
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        stopper = EarlyStopping(self.patience) if val_batch is not None else None

        n_fit, length, _ = s_norm.shape
        horizon = length - 1
        k_steps = max(1, min(self.rollout_horizon, horizon))

        # Per-member bootstrap weights over trajectories to encourage epistemic diversity
        member_weights = torch.tensor(
            rng.choice([0.2, 1.0, 1.0, 1.0], size=(self.n_members, n_fit)),
            dtype=torch.float32,
        )

        for epoch in range(self.epochs):
            net.train()
            order = rng.permutation(n_fit)
            for start in range(0, n_fit, self.batch_size):
                idx = order[start : start + self.batch_size]
                idx_t = torch.tensor(idx, dtype=torch.long)
                s_b = s_norm[idx_t]  # (B, H+1, D)
                u_b = u_norm[idx_t]  # (B, H, U)
                # Random window start per trajectory in minibatch
                max_t0 = max(1, horizon - k_steps + 1)
                t0 = int(rng.integers(0, max_t0))
                s_win = s_b[:, t0 : t0 + k_steps + 1, :]
                u_win = u_b[:, t0 : t0 + k_steps, :]

                optimizer.zero_grad()
                mean_all, log_std_all = net.encode_params(s_win)
                std_all = torch.exp(log_std_all)
                eps = torch.randn_like(std_all)
                z_post = mean_all + std_all * eps

                # Reconstruction + KL at all window steps
                recon_post = net.decoder(z_post)
                loss_recon = torch.mean((recon_post - s_win) ** 2)
                kl = -0.5 * torch.mean(1.0 + 2.0 * log_std_all - mean_all**2 - std_all**2)

                # Multi-step pure latent imagination for all M members
                target_means = mean_all.detach()
                loss_dyn = torch.tensor(0.0, dtype=torch.float32)
                for m in range(self.n_members):
                    w_m = member_weights[m, idx_t][:, None, None]  # (B, 1, 1)
                    z_cur = z_post[:, 0, :]
                    member_loss = torch.tensor(0.0, dtype=torch.float32)
                    for step in range(k_steps):
                        z_cur = net.step_member(m, z_cur, u_win[:, step, :])
                        pred_s = net.decoder(z_cur)
                        s_err = torch.mean(w_m[:, :, 0] * torch.mean((pred_s - s_win[:, step + 1, :]) ** 2, dim=-1, keepdim=True))
                        z_err = torch.mean(w_m[:, :, 0] * torch.mean((z_cur - target_means[:, step + 1, :]) ** 2, dim=-1, keepdim=True))
                        member_loss = member_loss + s_err + self.latent_consistency_weight * z_err
                    loss_dyn = loss_dyn + member_loss / k_steps
                loss_dyn = loss_dyn / self.n_members

                loss = loss_recon + self.kl_weight * kl + loss_dyn
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()

            if stopper is not None and val_batch is not None and ((epoch + 1) % self.check_every == 0 or epoch + 1 == self.epochs):
                art = self.predict_rollout_artifacts(
                    val_batch.states[:, 0, :],
                    val_batch.actions,
                    val_batch.disturbances,
                    n_samples=self.n_members,
                )
                assert art.states is not None
                diff = (art.states - val_batch.states) / self.state_std_
                val_score = float(np.sqrt(np.mean(diff**2)))
                snapshot = lambda: {k: v.detach().clone() for k, v in net.state_dict().items()}
                if stopper.update(epoch + 1, val_score, snapshot):
                    break

        if stopper is not None and stopper.best_state is not None:
            net.load_state_dict(stopper.best_state)
            self.selected_epochs_ = stopper.best_epoch
        else:
            self.selected_epochs_ = self.epochs
        net.eval()

    def encode_trajectories(self, batch: TrajectoryBatch) -> np.ndarray:
        """Return ground-truth encoded posterior means with shape ``(n, horizon + 1, latent_dim)``."""
        torch, _nn = _require_torch()
        if self.net_ is None or self.state_mean_ is None or self.state_std_ is None:
            raise RuntimeError("SharedEncoderRSSMEnsemble must be fit before encoding")
        self.net_.eval()
        s_norm = ((np.asarray(batch.states, dtype=np.float32) - self.state_mean_) / self.state_std_)
        with torch.no_grad():
            mean, _ = self.net_.encode_params(torch.tensor(s_norm, dtype=torch.float32))
            return mean.numpy().astype(float)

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
        torch, _nn = _require_torch()
        if self.net_ is None or self.state_mean_ is None or self.state_std_ is None:
            raise RuntimeError("SharedEncoderRSSMEnsemble must be fit before rollout")
        initial_states, actions, disturbances = validate_rollout_batch(initial_states, actions, disturbances)
        validate_history(history, initial_states.shape[0])
        self.net_.eval()

        batch_size, horizon, state_dim = initial_states.shape[0], actions.shape[1], initial_states.shape[-1]
        s0_norm = torch.tensor(((initial_states - self.state_mean_) / self.state_std_).astype(np.float32))
        controls = self._combine_controls(actions, disturbances)
        u_norm = torch.tensor(((controls - self.control_mean_) / self.control_std_).astype(np.float32))

        member_latents = np.empty((self.n_members, batch_size, horizon + 1, self.latent_dim), dtype=float)
        member_states = np.empty((self.n_members, batch_size, horizon + 1, state_dim), dtype=float)

        with torch.no_grad():
            z0, _ = self.net_.encode_params(s0_norm)
            z0_np = z0.numpy().astype(float)
            for m in range(self.n_members):
                z_cur = z0
                member_latents[m, :, 0, :] = z0_np
                member_states[m, :, 0, :] = initial_states
                for step in range(horizon):
                    z_cur = self.net_.step_member(m, z_cur, u_norm[:, step, :])
                    member_latents[m, :, step + 1, :] = z_cur.numpy().astype(float)
                    decoded = self.net_.decoder(z_cur).numpy().astype(float) * self.state_std_ + self.state_mean_
                    if project is not None:
                        decoded = np.asarray(project(step, decoded), dtype=float)
                    member_states[m, :, step + 1, :] = decoded

        mean_states = np.mean(member_states, axis=0)
        mean_latents = np.mean(member_latents, axis=0)
        k = int(n_samples) if int(n_samples) > 0 else self.n_members
        sel_states = np.stack([member_states[i % self.n_members] for i in range(k)], axis=0)
        sel_latents = np.stack([member_latents[i % self.n_members] for i in range(k)], axis=0)

        event_preds = None
        event_probs = None
        if evaluate_events is not None:
            event_preds = np.asarray(evaluate_events(mean_states), dtype=bool)
            votes = [np.asarray(evaluate_events(member_states[m]), dtype=float) for m in range(self.n_members)]
            event_probs = np.mean(np.stack(votes, axis=0), axis=0)

        return RolloutArtifacts(
            states=mean_states,
            state_samples=sel_states,
            latents=mean_latents,
            latent_samples=sel_latents,
            latents_aligned=True,
            event_probs=event_probs,
            event_preds=event_preds,
        )

    def predict_rollouts(
        self,
        initial_states: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
        project=None,
    ) -> np.ndarray:
        art = self.predict_rollout_artifacts(
            initial_states, actions, disturbances, history=history, n_samples=self.n_members, project=project
        )
        assert art.states is not None
        return art.states

    def predict_rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        history: np.ndarray | None = None,
    ) -> np.ndarray:
        initial_state, actions, disturbances = validate_rollout_inputs(initial_state, actions, disturbances)
        return self.predict_rollouts(initial_state[None, :], actions[None, :, :], disturbances[None, :, :], history=history)[0]

    def predict_rollout_samples(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        initial_state, actions, disturbances = validate_rollout_inputs(initial_state, actions, disturbances)
        art = self.predict_rollout_artifacts(
            initial_state[None, :], actions[None, :, :], disturbances[None, :, :], n_samples=n_samples
        )
        assert art.state_samples is not None
        return art.state_samples[:, 0, :, :]
