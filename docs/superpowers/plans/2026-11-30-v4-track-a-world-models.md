# `v4.0` Track A (Option A + Small JEPA) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline native execution in this session) or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the backward-compatible `v4.0` Track A multi-family world-model counterfactual refusal infrastructure (`RolloutArtifacts`, `SafetySystem`, two-tier Judge Arena, `Hopper-v5` safety environment, `EnsembleMLP`/`SharedEncoderRSSMEnsemble`/`LatentJEPAModel`, and `v4` exploratory spike runner) and execute the deterministic 3-seed laptop spike.

**Architecture:** Additive extensions to `src/scs/systems/base.py`, `src/scs/data/schemas.py`, `src/scs/models/base.py`, and `src/scs/signals.py` preserve 100% compatibility with frozen `v1`/`v2`/`v3` code. New `v4` components live in `src/scs/judges/`, `src/scs/systems/hopper_safety.py`, `src/scs/models/logistic_event.py`, `src/scs/models/rssm_v4.py`, `src/scs/models/jepa_world.py`, `src/scs/experiments/v4.py`, `configs/v4/hopper_spike.yaml`, and `scripts/v4_run.py`.

**Tech Stack:** Python 3.11+, NumPy, Pandas, SciPy, scikit-learn, PyTorch (CPU optional extra `[learned]`), Gymnasium + MuJoCo (optional extra `[control]`), pytest.

**Spec:** `docs/v4/design.md`

## Global Constraints

- Zero edits to frozen `docs/v3/protocol.md`, `configs/v3/stage_b.yaml`, or `v1`/`v2`/`v3` behavior.
- Core CI job (`pip install -e ".[dev]"` && `pytest -q`) has NO `torch`, `mujoco`, or `gymnasium`; all tests requiring those extras MUST use `pytest.importorskip(...)`.
- Never write local absolute paths or trigger `FORBIDDEN_CLAIM_PATTERNS` / `PRIVATE_PATTERNS` (`src/scs/experiments/public_release.py`) in committed files.
- Leave untracked `uv.lock` untouched; cache spike datasets/policies under gitignored `results/v4/hopper_spike_cache/`.
- Core 3-seed clean (`n_distractors=0`) spike must run deterministically on laptop CPU in `<= 30` min.

## Review Focus

1. **`disturbance_dim == 0` everywhere:** `TrajectoryBatch`, `SupportDistance`, `LinearNARX`, `EnsembleMLP`, `SharedEncoderRSSMEnsemble`, and `LatentJEPAModel` must handle `(batch, H, 0)` disturbances without division-by-zero or empty-array shape crashes. (Pinned in Tasks 1, 2, 4.)
2. **Unaligned latent ensembles (`latents_aligned=False`):** `LatentOODMahalanobisJudge` must score per-member against `encoded_latents[m]` and average scalar distances rather than averaging unaligned coordinates, and must survive low-rank/constant latent dimensions via covariance ridge regularization. (Pinned in Task 2.)
3. **Zero data leakage in JEPA & calibration ranker:** JEPA's encoder, predictor, safety probe, and binary probability threshold must fit strictly on `model_train`; `CalibrationSelectedRanker` must handle missing/NaN signals gracefully and map non-finite test scores to `+inf`. (Pinned in Tasks 2, 4, 5.)
4. **Distractor masking (`physical_state_mask`):** With `n_distractors=10`, physical-channel standardized RMSE must be invariant to distractor amplitude while reconstructive models still receive and predict all 21 dimensions. (Pinned in Tasks 3, 5.)
5. **Backward compatibility of legacy `v3` models & `.npz` files:** `load_batch` must read legacy `.npz` files without `event_labels`/`step_events`, and `predict_artifacts_compat` must wrap legacy `SimulatorModel` instances with zero modifications. (Pinned in Task 1.)

---

### Task 1: Backward-Compatible `v4` System, Schema, Model, and Signal Interfaces

**Files:**
- Modify: `src/scs/systems/base.py`, `src/scs/data/schemas.py`, `src/scs/models/base.py`, `src/scs/signals.py`
- Test: `tests/test_v4_interfaces.py`

**Interfaces:**
- Produces:
  - `TrajectoryBatch` optional fields: `event_labels: np.ndarray | None = None`, `event_names: tuple[str, ...] | None = None`, `step_events: np.ndarray | None = None`
  - `SafetySystem(Protocol)` in `src/scs/systems/base.py`
  - `RolloutArtifacts` dataclass & `predict_artifacts_compat(model, initial_states, actions, disturbances, history=None, n_samples=0, project=None, evaluate_events=None) -> RolloutArtifacts` in `src/scs/models/base.py`
  - `available_signals_for_system(system: object) -> frozenset[str]` in `src/scs/signals.py`

- [ ] **Step 1: Write failing tests in `tests/test_v4_interfaces.py`** covering optional `TrajectoryBatch` event fields & validation, `disturbance_dim == 0` round-trip in `save_batch`/`load_batch` (plus legacy `.npz` without event fields), `RolloutArtifacts` validation, `predict_artifacts_compat` wrapping legacy `HoldLastModel`/`EnsembleMLPModel` (populating member-vote `event_probs`), and `available_signals_for_system` for both full-state and non-invariant systems.
- [ ] **Step 2: Run `pytest tests/test_v4_interfaces.py -v`** and verify RED.
- [ ] **Step 3: Implement minimal additive extensions** in `src/scs/systems/base.py`, `src/scs/data/schemas.py`, `src/scs/models/base.py`, and `src/scs/signals.py` (keeping `subset_batch` propagating `event_labels`/`event_names`/`step_events`).
- [ ] **Step 4: Run `pytest tests/test_v4_interfaces.py tests/test_v3_bsm1_interface.py -v`** and verify GREEN.
- [ ] **Step 5: Commit** `feat(v4): add backward-compatible safety batch, artifact, and signal interfaces`.

---

### Task 2: Two-Tier `v4` Refusal Judge Arena (`src/scs/judges/`)

**Files:**
- Create: `src/scs/judges/__init__.py`, `src/scs/judges/base.py`, `src/scs/judges/signals.py`, `src/scs/judges/meta.py`
- Test: `tests/test_v4_judges.py`

**Interfaces:**
- Consumes: `TrajectoryBatch`, `RolloutArtifacts` (Task 1); `_tie_aware_risk_curve`, `_tie_aware_low_coverage_far` (from `src/scs/experiments/v3.py` or extracted shared utility)
- Produces:
  - `JudgeContext(batch, artifacts, encoded_latents=None)`
  - `SignalJudge(Protocol)` & `MetaRefusalJudge(Protocol)`
  - Tier-1 judges: `RandomJudge`, `ActionSupportJudge` (`support_only`), `StateActionSupportJudge` (`state_action_support`), `EpistemicUncertaintyJudge` (`uncertainty_only`), `LatentOODMahalanobisJudge` (`latent_ood_mahalanobis`, handling both `latents_aligned=True` and per-member `False` with covariance ridge regularization), `EventProbMarginJudge` (`event_prob_margin`)
  - Tier-2 meta-judge: `CalibrationSelectedRanker` (`calibration_selected_ranker` over finite Tier-1 columns, selecting via tie-aware FAR on `selection_coverages` + calibration AUROC tie-break, mapping non-finite test values to `+inf`)

- [ ] **Step 1: Write failing tests in `tests/test_v4_judges.py`** testing each Tier-1 judge (including `disturbance_dim == 0`, missing artifacts returning `NaN`, `latents_aligned=True` and `False` per-member Mahalanobis with singular/constant latent dims, `event_prob_margin` ranking uncertain `p=0.5` riskier than confident `p=0.01/0.99`), and `CalibrationSelectedRanker` picking the clean signal over an anti-correlated trap signal and handling non-finite test scores.
- [ ] **Step 2: Run `pytest tests/test_v4_judges.py -v`** and verify RED.
- [ ] **Step 3: Implement `src/scs/judges/`** modules cleanly.
- [ ] **Step 4: Run `pytest tests/test_v4_judges.py -v`** and verify GREEN.
- [ ] **Step 5: Commit** `feat(v4): add two-tier SignalJudge and MetaRefusalJudge arena`.

---

### Task 3: `Hopper-v5` Continuous-Control Safety System, Distractors, and Counterfactual Splits

**Files:**
- Modify: `pyproject.toml` (add `control = ["gymnasium[mujoco]"]`), `.gitignore` (add `results/v4/hopper_spike_cache/`)
- Create: `src/scs/systems/hopper_safety.py`
- Test: `tests/test_v4_hopper_system.py`

**Interfaces:**
- Consumes: `TrajectoryBatch`, `SafetySystem` (Task 1)
- Produces:
  - `HopperSafetySystem(n_distractors: int = 0)` implementing `SafetySystem` (`state_dim = 11 + n_distractors`, `action_dim = 3`, `disturbance_dim = 0`, `event_names = ("unsafe_fall",)`, `has_full_state_invariants = False`, `physical_state_mask`, `evaluate_events(states)`, `evaluate_step_events(states)`)
  - `train_or_load_hopper_policy(seed: int, cache_dir: Path | None = None) -> MLPPolicy` (lightweight deterministic CPU ARS/ES hopping controller clipped to `[-0.65, 0.65]` targeting ~5%–15% nominal fall rate)
  - `generate_hopper_spike_dataset(seed: int, *, horizon: int = 40, n_train: int = 300, n_cal_id: int = 150, n_cal_shift: int = 150, n_test_id: int = 200, n_test_action_shift: int = 400, n_test_boundary_combo: int = 400, n_distractors: int = 0, cache_dir: Path | None = None) -> dict[str, TrajectoryBatch]`

- [ ] **Step 1: Write failing tests in `tests/test_v4_hopper_system.py`** (pure-NumPy tests for `evaluate_events`, `evaluate_step_events`, deterministic distractor generator, `physical_state_mask`; plus `gymnasium`/`mujoco`-gated tests verifying fixed-horizon `(H+1, 11+D)` finite rollouts, disjoint splits with zero scenario-hash overlap, in-range `[-0.65, 0.65]` torques on `test_boundary_combo`, and deterministic caching).
- [ ] **Step 2: Run `pytest tests/test_v4_hopper_system.py -v`** and verify RED.
- [ ] **Step 3: Implement `src/scs/systems/hopper_safety.py`**, update `pyproject.toml` and `.gitignore`.
- [ ] **Step 4: Run `pytest tests/test_v4_hopper_system.py -v`** and verify GREEN.
- [ ] **Step 5: Commit** `feat(v4): add Hopper-v5 safety system, distractors, and counterfactual shifts`.

---

### Task 4: Multi-Family World-Model Zoo (`logistic_event`, `rssm_v4_ensemble`, `jepa_latent`)

**Files:**
- Create: `src/scs/models/logistic_event.py`, `src/scs/models/rssm_v4.py`, `src/scs/models/jepa_world.py`
- Test: `tests/test_v4_models.py`

**Interfaces:**
- Consumes: `TrajectoryBatch`, `RolloutArtifacts`, `EarlyStopping` (Task 1)
- Produces:
  - `LogisticEventBaseline` (`model_id = "logistic_event_baseline"`): pure sklearn probabilistic event baseline on `(s_0, mean(a), std(a))` returning `RolloutArtifacts(states=None, event_probs=..., event_preds=...)`
  - `SharedEncoderRSSMEnsemble` (`model_id = "rssm_v4_ensemble"`): PyTorch shared encoder + decoder + 5-member pure-latent-imagination transition ensemble emitting `states`, `state_samples`, `latents`, `latent_samples` (`latents_aligned=True`), member-vote `event_probs`, and `encode_trajectories(batch)`
  - `LatentJEPAModel` (`model_id = "jepa_latent"`): PyTorch encoder + EMA target encoder + 5-member action-conditioned residual predictor ensemble (multi-step rollout loss + VICReg variance/covariance regularization) + frozen-encoder MLP safety readout head calibrated strictly on `model_train` internal validation tail, emitting `states=None`, `latents`, `latent_samples` (`latents_aligned=True`), `event_probs`, `event_preds`, and `encode_trajectories(batch)`

- [ ] **Step 1: Write failing tests in `tests/test_v4_models.py`** testing `LogisticEventBaseline` (pure sklearn, runs in base CI), plus `torch`-gated tests for `SharedEncoderRSSMEnsemble` and `LatentJEPAModel` verifying artifact shapes, `latents_aligned=True`, `states is None` for JEPA, non-collapsed latent variance (`std > 0.05`), deterministic seeding, `disturbance_dim == 0` handling, and `encode_trajectories` compatibility with `LatentOODMahalanobisJudge`.
- [ ] **Step 2: Run `pytest tests/test_v4_models.py -v`** and verify RED.
- [ ] **Step 3: Implement `logistic_event.py`, `rssm_v4.py`, and `jepa_world.py`**.
- [ ] **Step 4: Run `pytest tests/test_v4_models.py -v`** and verify GREEN.
- [ ] **Step 5: Commit** `feat(v4): add logistic event baseline, shared-encoder RSSM ensemble, and latent JEPA world model`.

---

### Task 5: `v4` Exploratory Spike Runner, Gate G1–G4 Evaluator, Config, and CLI

**Files:**
- Create: `src/scs/experiments/v4.py`, `configs/v4/hopper_spike.yaml`, `scripts/v4_run.py`
- Test: `tests/test_v4_runner.py`

**Interfaces:**
- Consumes: Tasks 1–4 (`SafetySystem`, `RolloutArtifacts`, `predict_artifacts_compat`, `src/scs/judges/`, `HopperSafetySystem`, `LogisticEventBaseline`, `EnsembleMLPModel`, `SharedEncoderRSSMEnsemble`, `LatentJEPAModel`)
- Produces:
  - `run_v4_spike(config_path, output_dir, workers=0) -> dict[str, Any]` writing `v4_spike_results.csv`, `v4_spike_eligibility.csv`, `v4_spike_gates.json`, and `v4_spike_report.md` (explicitly labeled *exploratory*)
  - Automated G1–G4 gate evaluation (`evaluate_v4_gates`) on `pool_all`, `pool_boundary`, and `test_boundary_combo` across `bad_rmse`, `bad_event`, and `false_safe_event`, using physical-channel standardized RMSE and `v3`-style calibration-only $k \times p_{99}$ threshold derivation

- [ ] **Step 1: Write failing tests in `tests/test_v4_runner.py`** using a fast pure-NumPy synthetic `SafetySystem` fixture (runs in base CI without `torch`/`mujoco`) testing end-to-end eligibility (both reconstructive + non-reconstructive), calibration-only `bad_rmse` threshold derivation, `pool_all`/`pool_boundary` scoring, `false_safe_event` scoring, zero split-overlap verification, and Gate G1–G4 evaluation logic.
- [ ] **Step 2: Run `pytest tests/test_v4_runner.py -v`** and verify RED.
- [ ] **Step 3: Implement `src/scs/experiments/v4.py`, `configs/v4/hopper_spike.yaml`, and `scripts/v4_run.py`**.
- [ ] **Step 4: Run `pytest tests/test_v4_runner.py -v`** and verify GREEN.
- [ ] **Step 5: Commit** `feat(v4): add Track A exploratory spike runner, config, and G1-G4 gate evaluator`.

---

### Task 6: Execute 3-Seed `Hopper-v5` Laptop Spike, Full Verification, and Open Track A PR

- [ ] **Step 1: Run the 3-seed clean (`n_distractors=0`) `Hopper-v5` spike:**
  `caffeinate -i .venv/bin/python -u scripts/v4_run.py --config configs/v4/hopper_spike.yaml --output results/v4/hopper_spike --workers 0`
- [ ] **Step 2: Inspect `results/v4/hopper_spike/v4_spike_report.md` and `v4_spike_gates.json`** honestly (recording exact G1–G4 outcomes without gaming or post-hoc tuning; optionally run `n_distractors=10` ablation if clean spike finishes well inside the 30-min budget).
- [ ] **Step 3: Run full repo verification** matching `.github/workflows/ci.yml`:
  - `PATH="$PWD/.venv/bin:$PATH" pytest -q` (restore any legacy report timestamps if needed, and verify `test_public_release_readiness.py` passes cleanly!)
  - Verify `tests/test_v4_*.py` and `tests/test_v3_*.py` all pass.
  - Verify `docs/v3/protocol.md` and `configs/v3/stage_b.yaml` have zero diff vs. `origin/main`.
- [ ] **Step 4: Commit spike outputs (`results/v4/hopper_spike/`)**, push `origin/v4/track-a-world-models`, and open PR 2 against `main` via `gh pr create`.
