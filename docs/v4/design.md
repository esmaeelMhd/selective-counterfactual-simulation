# `v4.0` Design Document: Multi-Family World-Model Counterfactual Refusal (Track A: Option A + Small JEPA)

> **Status & Isolation Boundary**
> - **Status:** Approved design doc for Track A (`v4.0` exploratory spike & benchmark infrastructure).
> - **Pre-registration boundary:** Frozen `v3` configs (`configs/v3/stage_b.yaml`), protocol (`docs/v3/protocol.md`), Stage A/B code paths, and confirmatory Stage B results (`results/v3/stage_b/`, PR #5) are untouched. All `v4` additions are backward-compatible and additive.

---

## 1. Intent & Why

Confirmatory `v3` Stage B (`results/v3/stage_b/stage_b_report.md`) established a sharp empirical split on BSM1:
- **Q1 (`bad_rmse`): Yes** (`+0.753` / `97.8%` relative FAR drop at 5%, `+0.742` / `97.6%` at 10%).
- **Q2 (`bad_event`): No** (CIs cross zero at 5% and 10%; every judge underperforms random at 25% coverage).
- **Q3 (`event_guard_no_invariant`): No** (`room_for_q3 = True` at both coverages; max-rank guarding was poisoned by action-distance `support_only` anti-correlating with `bad_event`).

However, two gaps limit `v3` as a broad world-models benchmark:
1. **Single eligible architecture family on BSM1:** Only `lstm_world` and `ensemble_lstm` passed calibration eligibility (`recurrent_world` RSSM failed).
2. **Interface coupling to full-state reconstruction & process-specific event rules:** Existing `SimulatorModel` and `DynamicalSystem` protocols assume decoded state rollouts and hardcoded `system_id` event checks, preventing direct evaluation of non-reconstructive latent predictors (JEPA), simulator-emitted safety flags, event-boundary uncertainty, and latent-space OOD judges.

**`v4.0` Track A goal:** Extend `selective-counterfactual-simulation` into a multi-family **World Model Counterfactual Refusal Benchmark** by adding a state-based continuous-control & safety track (Track 2, alongside frozen `v3` BSM1 as Track 1) comparing **state-space ensembles, shared-encoder latent generative RSSMs, and non-reconstructive latent JEPAs + safety probes** under shifts that defeat trivial action-norm filtering.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Compare 3 distinct world-model families (`ensemble_mlp`, `rssm_v4_ensemble`, `jepa_latent`) on the same continuous-control safety benchmark.
- Test false-safe counterfactual hallucinations ("imagination optimism") under both **out-of-range action shifts** and **in-range boundary / state-action combination shifts** (directly informed by Stage B's finding that action-only `support_only` fails on operational events).
- Promote latent rollout artifacts, simulator safety events, and two-tier refusal judges (`SignalJudge`, `MetaRefusalJudge`) to clean backward-compatible interfaces without breaking any `v1`/`v2`/`v3` code or tests.
- Validate via a deterministic, laptop-CPU-reproducible 3-seed exploratory spike (`Hopper-v5`) governed by quantitative expansion gates (G1–G4) before scaling to multiple environments and 10-seed confirmatory `v4` splits.

### Non-Goals
- Pixel/video-based world models (deferred until vector-state refusal is proven and GPU compute is justified).
- Closed-loop RL policy optimization or claims of deployment readiness.
- Modifying frozen `v3` protocols, configs, or Stage B results.

### Anti-Goals
- **Trivial action-norm solvability:** Shift designs where action-only `support_only` hits near-zero FAR across 5%–25% coverage.
- **Degenerate safety targets:** Environments where `bad_event` is <1% or >99%.
- **Apples-to-oranges JEPA metrics:** Fabricating state RMSE for a non-reconstructive JEPA or leaking calibration/test rows into its safety probe.

---

## 3. Constraints

1. **Zero mutation of frozen `v3`:** `docs/v3/protocol.md`, `configs/v3/stage_b.yaml`, and Stage A/B execution remain unchanged and reproducible.
2. **Backward compatibility:** Existing `SimulatorModel`, `DynamicalSystem`, `TrajectoryBatch` `.npz` files, and CI test jobs (`pip install -e ".[dev]"`, no torch/mujoco required for core tests) must stay green.
3. **Optional dependencies:** `gymnasium[mujoco]` lives under optional extra `[control]` in `pyproject.toml`; tests needing `torch` or `mujoco` skip cleanly when those extras are absent.
4. **Laptop CPU budget:** Core 3-seed clean (`n_distractors=0`) spike targets `<= 30` min on laptop CPU with deterministic seeding.
5. **Split discipline:** Simulators and safety readout probes fit on `model_train` only; judges fit on `model_train` + `judge_calibration_*`; metrics score on `judge_test_*` with verified zero scenario-hash overlap.

---

## 4. Approaches Considered

| Approach | Trade-offs | Decision |
|---|---|---|
| **A (Pure state-based control, reconstructive models only)** | Clean metric alignment, but leaves interfaces untested for non-reconstructive latent predictors (JEPA). | Rejected as standalone |
| **A + Small JEPA (Selected)** | Small incremental interface delta, laptop-CPU runnable, avoids betting the benchmark on a 2-model ablation, and directly tests reconstructive vs. non-reconstructive refusal side-by-side. | **Selected** |
| **B (Pure JEPA vs. one generative model)** | Narrow 2-model ablation; vulnerable to metric mismatch and stalls if one model underfits. | Rejected |
| **C (Pixel environments)** | Breaks 3D `TrajectoryBatch`, demands multi-GPU multi-seed training, confounds rendering blur with dynamics/safety error. | Deferred |

---

## 5. Architecture & Interface Extensions

### 5.1 Existing Capabilities vs. Proposed `v4` Extensions

| Component | Existing (`v3`) | Proposed `v4.0` Extension |
|---|---|---|
| **System protocol (`src/scs/systems/base.py`)** | `DynamicalSystem` (`state_dim`, `action_dim`, `disturbance_dim`, `reset`, `step`, `rollout`, `invariant_residual`, `repair_amount`). | Add optional `SafetySystem` protocol providing `event_names: tuple[str, ...]`, `has_full_state_invariants: bool`, optional `physical_state_mask: np.ndarray \| None`, `evaluate_events(states) -> np.ndarray`, and `rollout_with_events(...) -> tuple[states, event_bits, step_events]`. |
| **Batch container (`src/scs/systems/base.py`, `src/scs/data/schemas.py`)** | `TrajectoryBatch` stores 3D `states`, `actions`, `disturbances` (shape `(n, H, 0)` valid), `scenario_type`, `split`, `system_id`, `measured_history`. | Add optional fields defaulting to `None`: `event_labels: np.ndarray \| None` `(n, n_events)` bool, `event_names: tuple[str, ...] \| None`, and `step_events: np.ndarray \| None` `(n, H+1, n_events)` bool. Persist optionally in `save_batch`/`load_batch`. |
| **Model protocol (`src/scs/models/base.py`)** | `SimulatorModel` returns decoded `(H+1, state_dim)` states. `RecurrentWorldModel` (`recurrent_world.py`) discards internal latents. | Keep `SimulatorModel` and `RecurrentWorldModel` untouched. Add `RolloutArtifacts`, `predict_artifacts_compat`, and optional model methods `predict_rollout_artifacts(...) -> RolloutArtifacts` and `encode_trajectories(batch) -> np.ndarray`. |
| **Signal registry (`src/scs/signals.py`)** | Hardcodes `if system_id == "bsm1"` to drop invariant/repair signals. | Add capability-aware `available_signals_for_system(system)` reading `has_full_state_invariants` while preserving `available_signals("bsm1")`. |
| **Refusal judges (`src/scs/judges/`)** | Hardcoded columns in `v3.py`; `SupportDistance` uses `[actions, disturbances]` only. | Two-tier contract: **Tier-1 `SignalJudge`** (unsupervised scalar risk scorers) and **Tier-2 `MetaRefusalJudge`** (supervised calibration rankers/guards). |

### 5.2 Concrete Contracts

```python
@dataclass(frozen=True)
class RolloutArtifacts:
    states: np.ndarray | None                    # (batch, H+1, state_dim) or None for pure JEPA
    state_samples: np.ndarray | None = None      # (n_samples, batch, H+1, state_dim)
    latents: np.ndarray | None = None            # (batch, H+1, latent_dim) when latents_aligned=True
    latent_samples: np.ndarray | None = None     # (n_samples, batch, H+1, latent_dim)
    latents_aligned: bool = True                 # False if ensemble members have independent latent spaces
    event_probs: np.ndarray | None = None        # (batch, n_events) in [0, 1]
    event_preds: np.ndarray | None = None        # (batch, n_events) bool


@dataclass(frozen=True)
class JudgeContext:
    batch: TrajectoryBatch
    artifacts: RolloutArtifacts
    encoded_latents: np.ndarray | None = None    # (batch, H+1, D) if aligned, else (M, batch, H+1, D)
```

### 5.3 Metric & Eligibility Rules (Pooled Across Seeds `0–2` on `judge_calibration_id`)
1. **Baselines (`model_train`):** `hold_last`, `linear_narx`, and `logistic_event_baseline` (L2-regularized logistic regression on `(s_0, mean(a), std(a))` predicting trajectory `event_labels`).
2. **Reconstructive eligibility (`ensemble_mlp`, `rssm_v4_ensemble`):** Strictly beat `hold_last` and `linear_narx` on standardized physical-channel RMSE (`physical_state_mask`), **and** achieve pooled `balanced_accuracy > 0.50` on `judge_calibration_id`.
3. **Non-reconstructive eligibility (`jepa_latent`):** Frozen-encoder safety probe strictly beats `logistic_event_baseline` on Brier score and AUROC, beats `linear_narx`-decoded events on balanced accuracy, and achieves pooled `judge_calibration_id` **AUROC `>= 0.85`**.
4. **Targets:**
   - `bad_rmse` (reconstructive only; `N/A` for pure JEPA): standardized physical-channel RMSE exceeding calibration-only $k \times p_{99}$ threshold ($k \ge 2$, smallest whole multiple not exceeded by any eligible model on `judge_calibration_id`, verified by `threshold_share_check` 1%–99% bad on calibration).
   - `bad_event` (all models): `any(true_event_bits != pred_event_bits)`. Reconstructive models use mean-trajectory `evaluate_events(artifacts.states)` (v3-consistent) while populating `event_probs` via member voting across `state_samples`. JEPA thresholds `event_probs` strictly on an internal `model_train` validation tail.
   - `false_safe_event` (secondary diagnostic): `true_unsafe == True` AND `pred_unsafe == False`, scored with the `bad_event`-calibrated ranker by default (and a `false_safe`-refit variant logged as secondary diagnostic).

---

## 6. Laptop-Reproducible Exploratory Spike (`Hopper-v5`)

- **Environment:** `Hopper-v5` (`gymnasium[mujoco]`, `terminate_when_unhealthy=False`, `state_dim=11`, `action_dim=3`, `disturbance_dim=0`, $H=40$). Ground-truth safety event `unsafe_fall`: at any step $t \in [1, H]$, height $z < 0.7$ or torso pitch $|\theta| > 0.2$ rad.
- **Optional distractor ablation (`n_distractors=10`):** Appends 10 deterministic bounded oscillators (seeded per-trajectory phase/frequency, identical dynamics across splits, zero irreducible step noise). `physical_state_mask` keeps `bad_rmse` and G1 RMSE on the 11 physical channels while reconstructive models predict all 21 dimensions. Core budget & Gates G1/G2 govern `n_distractors=0`; `n_distractors=10` is a secondary diagnostic for G3(b).
- **Behavior policy & splits (seeds `0, 1, 2`):** Lightweight deterministic CPU-trained (or cached) continuous hopping controller with torques clipped to `[-0.65, 0.65]` targeting a 5%–15% natural `unsafe_fall` rate over 40-step windows:
  - `model_train`: 300 trajectories.
  - `judge_calibration_id`: 150 trajectories; `judge_calibration_shift`: 150 mild-shift trajectories (`1.15x–1.30x` action scale + mild perturbation).
  - `judge_test` (1,000 scenarios/seed from disjoint episodes): `test_id` (200), `test_action_shift` (400, `1.35x–1.55x` clipped to `[-1, 1]`), `test_boundary_combo` (400, **in-range** `[-0.65, 0.65]` chunk-permuted/phase-shifted actions starting from elevated-tilt boundary states $|\theta_0| \in [0.10, 0.19]$ rad).
- **World-model zoo (CPU PyTorch, 15% internal `model_train` validation early stopping):**
  1. Baselines: `hold_last`, `linear_narx`, `logistic_event_baseline`.
  2. `ensemble_mlp`: 5-member state-space delta-MLP ensemble (reused from `v3`, emitting `RolloutArtifacts` with member-vote `event_probs`).
  3. `rssm_v4_ensemble`: shared encoder + decoder (`latent_dim=16`, Gaussian latent + KL) + 5-member latent dynamics ensemble performing pure latent imagination (`latents_aligned=True`, `encode_trajectories`), leaving `v3` `RecurrentWorldModel` untouched.
  4. `jepa_latent`: MLP encoder $E_\theta(s_t) \to \mathbb{R}^{16}$, EMA target encoder ($\tau=0.99$), 5-member action-conditioned residual latent predictor ensemble trained with multi-step rollout loss ($k=1 \dots 8$) + VICReg variance/covariance regularization, plus frozen-encoder MLP safety probe $g_\psi(z_t) \to p(\text{unsafe}_t)$ trained on `model_train` only.
- **Judges (coverages `0.05, 0.10, 0.25, 0.50`; Stage B validated `0.10`/`0.25` as the key non-ceiling band):**
  - Tier 1: `random_baseline`, `support_only`, `state_action_support`, `uncertainty_only`, `latent_ood_mahalanobis` (open-loop imagined latents vs. ground-truth `encode_trajectories(model_train)`), `event_prob_margin`.
  - Tier 2: `calibration_selected_ranker` over all finite Tier-1 signals for that model, selecting on mean tie-aware calibration FAR across `0.10` and `0.25` coverage.
- **Evaluation pools:** `pool_all` (1,000/seed), `pool_boundary` (`test_id + test_boundary_combo`, 600/seed), plus `test_boundary_combo` alone (400/seed) as within-shift diagnostic.

---

## 7. Quantitative Go / Pivot / Stop Expansion Gates (Clean `n_distractors=0` Spike)

| Gate | Pass Criterion |
|---|---|
| **G1: Eligibility** | Pooled seeds `0–2` on `judge_calibration_id`: `>= 1` reconstructive model passes RMSE + `balanced_accuracy > 0.50`, **and** `jepa_latent` beats `logistic_event_baseline` (Brier & AUROC), beats `linear_narx` (balanced accuracy), and achieves AUROC `>= 0.85`. |
| **G2: Non-Ceiling Failure Regime** | On `pool_boundary` (mean across eligible models): `bad_event` rate in **15%–60%**, and action-only `support_only` leaves `FAR >= 0.05` at **both `0.10` and `0.25` coverage**. |
| **G3: Diagnostic Separation** | Consistent sign across all 3 seeds: **(a)** on `pool_boundary` (`0.10` or `0.25`), `latent_ood_mahalanobis` or `uncertainty_only` cuts `bad_event` FAR by `>= 0.05` over `support_only`; **OR (b)** best eligible reconstructive model vs. `jepa_latent` diverge by `>= 0.05` `bad_event` FAR (`0.10`/`0.25`) or show opposite `false_safe_event` patterns on clean vs. `n_distractors=10`; **OR (c)** on `pool_all` (reconstructive mean), refusal achieves `>= 0.10` `bad_rmse` margin while all judges leave `bad_event` `FAR >= 0.05` at both `0.10` and `0.25`. |
| **G4: Budget & Integrity** | Clean 3-seed spike finishes in `<= 30` min on laptop CPU, reproduces deterministically, and keeps all `v1`/`v2`/`v3` tests green. |

---

## 8. Resolved Stage B Dependencies

Stage B (`results/v3/stage_b/stage_b_report.md`) resolved all three open dependencies:
1. **Primary coverages:** BSM1 showed no Q3 ceiling at `0.05`/`0.10` on `bad_event`, and showed complete collapse of all judges (including `uncertainty_only`) by `0.25` — confirming `0.10` and `0.25` as the informative selection band for the `v4` spike.
2. **Baseline guard:** `event_guard_no_invariant` failed Q3 specifically because pooling anti-correlated `support_only` degraded epistemic uncertainty — motivating `v4`'s inclusion of `event_prob_margin`, `state_action_support`, and `latent_ood_mahalanobis` alongside `support_only` and `uncertainty_only`.
3. **Track 1 → Track 2 continuity:** Track 1 (BSM1) proves `Q1 Yes, Q2 No, Q3 No` on a single LSTM family in a physical process plant; Track 2 tests whether multi-family world models (Ensemble MLP, Shared-Encoder RSSM, Latent JEPA) and event/latent refusal signals overcome that failure on continuous control.
