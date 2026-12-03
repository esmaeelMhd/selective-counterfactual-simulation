# `v3` Paper Outline: Selective Counterfactual Simulation for Learned World Models

> **Status & Discipline**
> - **Venue status:** Candidate target — e.g., an **ICLR 2027 World Models Workshop** (short paper, 4–6 pages + appendix), **arXiv** preprint, or **TMLR**. Not a confirmed submission plan.
> - **Confirmatory provenance:** Executed once against frozen `docs/v3/protocol.md` (`protocol_sha256: 3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9`) and `configs/v3/stage_b.yaml` on clean tree `git_commit: 692e15ae6f9f5c664439519cb959485372a16335` (`git_dirty: False`).
> - **Exploratory vs. confirmatory:** `results/v3/stage_a/stage_a_report.md` is strictly exploratory and does not answer Q1–Q3. Confirmatory numbers come from `results/v3/stage_b/stage_b_report.md` and `results/v3/stage_b/stage_b_results.csv` (PR #5). Per `docs/v3/plan.md`, final prose claims remain to be signed off by hand by the author.

---

## Working Title Options

1. **Can a Learned World Model Know When Its Counterfactual Rollout Is Wrong? A Pre-Registered Refusal Benchmark**
2. **Trajectory Refusal Works, Operational Event Refusal Fails: A Pre-Registered Benchmark for Counterfactual World Models**
3. **Selective Counterfactual Simulation: Separating Trajectory Drift from Limit-Violation Hallucinations Under Control Shift**

---

## Target Structure (4–6 Page Workshop Format + Appendix)

### Abstract (~160 words)
- **Problem:** Action-conditioned world models and learned physical simulators are used to evaluate counterfactual ("what if?") interventions beyond their training distribution. Standard evaluation measures average trajectory error, leaving open whether refusal signals reliably reject rollouts that mispredict operational limit-violation events.
- **Protocol:** We introduce a pre-registered, two-stage selective-prediction benchmark for open-loop counterfactual simulation. Refusal judges rank unseen rollouts from lowest to highest risk; tie-aware false-accept rate (FAR) is measured at primary coverages (5%, 10%) and descriptive higher coverages (25%, 50%, 75%) on two targets: standardized trajectory RMSE (`bad_rmse`) and operational limit-violation disagreement (`bad_event`).
- **Confirmatory Benchmark:** After exploratory Stage A on three ODE systems, we freeze the protocol and evaluate once on **BSM1**, a partially observed 136-state activated-sludge wastewater plant (`bsm2-python`), across 10 seeds and 2,000 shifted scenarios per seed (dry hold-out, `1.8x–2.2x` aeration control shift, rain weather, and combined shift).
- **Findings (from frozen Stage B numbers):** Among eligible learned models (`ensemble_lstm`, `lstm_world`), calibrated refusal cuts `bad_rmse` FAR by **97.8%** at 5% coverage (`+0.753`, 95% CI `[0.728, 0.774]`) and **97.6%** at 10% (`+0.742`, CI `[0.728, 0.755]`) — **Q1: Yes**. On `bad_event`, the same calibrated ranker fails both primary coverages (`+0.063`, CI `[-0.032, +0.138]` at 5%; `+0.043`, CI `[-0.015, +0.104]` at 10%) — **Q2: No** — and the pre-registered `event_guard_no_invariant` fails despite genuine room above zero (`room_for_q3 = True`) — **Q3: No**. Post-hoc diagnostics show action-distance `support_only` cuts `bad_rmse` FAR yet is anti-correlated with `bad_event` (`0.471` vs. `0.249` random on `ensemble_lstm` at 5%), and by 25% coverage every tested judge underperforms random ranking on `bad_event`.

---

### Section 1: Introduction (~0.75–1.0 page)
1. **The World-Model Abstention Gap:** Open-loop counterfactual evaluation requires knowing *when to refuse* an unreliable rollout, not merely minimizing average MSE.
2. **Closest Prior Work (`docs/v3/prior_work.md`):**
   - Selective classification (Geifman & El-Yaniv, NeurIPS 2017): i.i.d. single-step classification, no multi-step intervention shift.
   - Conformal prediction for dynamical models (Lindemann et al., IEEE RA-L 2023): forecast tubes rather than refusal of a simulator's own counterfactual event predictions.
   - Offline MBRL pessimism (MOReL, Kidambi et al., NeurIPS 2020; MOPO, Yu et al., NeurIPS 2020): indirect policy return rather than per-scenario `bad_rmse` vs. `bad_event` FAR curves.
3. **Pre-Registered Questions (Q1–Q3):** State verbatim from `docs/v3/protocol.md`.
4. **Hero Figure Plan (3 panels, generated from Stage B CSV):**
   - (a) Illustrative BSM1 rollout showing moderate/acceptable state error alongside a missed effluent-limit crossing.
   - (b) BSM1 risk–coverage curves (`0.05, 0.10, 0.25, 0.50, 0.75`) contrasting `bad_rmse` (steep drop to near-zero FAR) vs. `bad_event` (flat/worse-than-random curve at 25%+ and `support_only` inversion at 5%–10%).
   - (c) Seed-level 95% bootstrap margin plot for Q1, Q2, and Q3.

---

### Section 2: Problem Formulation & Frozen Protocol (~1.0 page)
- Scenario definition, tie-aware expected FAR under uniform tie-breaking, non-finite handling.
- Dual targets (`bad_rmse` standardized threshold `0.4691` on BSM1 vs. 5-bit per-limit effluent `bad_event`).
- Frozen decision rules (`coverage_rule: both` at 5% & 10%, practical cuts `abs >= 0.05` & `rel >= 0.10`, 95% seed-level bootstrap CI `> 0`, descriptive `0.25/0.50/0.75`, `room_for_q3` reporting).
- Anti-leakage discipline: calibration-only model eligibility vs. `hold_last` and `linear_narx`, time-blocked early stopping inside `model_train` (18-window overlap gap), zero calibration/test scenario-hash overlap, `git_dirty=False` & `protocol_sha256` lock.
- Refusal signals (`support_distance`, native epistemic `uncertainty_score`, `disagreement_score`, and full-state-only `invariant_residual`/`repair_amount`) and judges (`calibration_selected_candidate_ranker`, `event_guard_no_invariant`).

---

### Section 3: Exploratory Stage A (ODE Systems, `stage_a_report.md`) (~0.5 page)
*Explicitly labeled exploratory — does not answer Q1–Q3.*
- 3 ODEs (`two_tank`, `cstr`, `heat_exchanger`), $H=32$, 10 seeds, $\ge 2{,}000$ test scenarios/seed.
- Eligibility filters out weak surrogates (`heat_exchanger`: 0 eligible learned models vs. `linear_narx` `0.0032`).
- Degeneracy check catches `two_tank` `bad_event` (`0.0000`).
- `cstr` hits low-coverage ceiling (`room_for_q3 = False` at 5%/10%), motivating descriptive coverages `0.25/0.50/0.75`.

---

### Section 4: Confirmatory Stage B (BSM1 Wastewater Plant) (~1.5–1.75 pages)

#### 4.1 System & Splits
- `bsm2-python` (BSD 3-Clause), 136 internal states, 5 measured effluent variables (`s_nh`, `total_n`, `cod`, `tss`, `bod5`), 15-min history + 480-min open-loop rollout, $\pm 10\%$ per-window flow/load perturbation.
- Disjoint temporal blocks of 7 unique dry days + repaired rain event `[8.0, 11.0)`, 4 test splits × 500 = 2,000 scenarios/seed/model across seeds `0–9` (conditional on 4 independent dry and 8 independent rain windows).

#### 4.2 Confirmatory Tables (From `results/v3/stage_b/stage_b_report.md`)
- **Table 1 (Eligibility, `judge_calibration_id` standardized RMSE):** `ensemble_lstm` (`0.1024`, eligible), `lstm_world` (`0.1574`, eligible), `linear_narx` (`0.2308`, baseline), `recurrent_world` (`0.3737`, ineligible), `hold_last` (`0.8749`, baseline), `mlp_state_space` (`1.9232`, ineligible).
- **Table 2 (Q1 & Q2 Primary Coverages, `calibration_selected_candidate_ranker` vs. `random_baseline`):**
  - `bad_rmse` @ 5%: `bad_share=0.7626`, margin `+0.7530` (`97.8%` rel), CI `[0.7277, 0.7740]` (width `0.0463`) → **PASS**.
  - `bad_rmse` @ 10%: `bad_share=0.7626`, margin `+0.7423` (`97.6%` rel), CI `[0.7280, 0.7554]` (width `0.0274`) → **PASS (Q1 = Yes)**.
  - `bad_event` @ 5%: `bad_share=0.2654`, margin `+0.0628` (`23.6%` rel), CI `[-0.0319, +0.1375]` (width `0.1695 > 0.10`, `precision_pass=False`) → **FAIL**.
  - `bad_event` @ 10%: `bad_share=0.2654`, margin `+0.0425` (`15.7%` rel), CI `[-0.0154, +0.1041]` (width `0.1194`) → **FAIL (Q2 = No)**.
- **Table 3 (Q3 Event Guard `event_guard_no_invariant` on `ensemble_lstm`, `room_for_q3 = True`):**
  - `bad_event` @ 5%: guard FAR `0.1900` vs. primary `0.1880` (`-0.0020`, CI `[-0.1029, +0.1001]`) and simple `0.1860` (`-0.0040`, CI `[-0.1064, +0.1051]`) → **FAIL**.
  - `bad_event` @ 10%: guard FAR `0.2355` vs. primary `0.2135` (`-0.0220`, CI `[-0.0794, +0.0427]`) and simple `0.2400` (`+0.0045`, CI `[-0.0655, +0.0840]`) → **FAIL (Q3 = No)**.
- **Table 4 (Descriptive Coverages `0.25 / 0.50 / 0.75`):**
  - `bad_rmse` @ 25%: `random=0.7610`, `primary=0.0861`, `uncertainty_only=0.0422`, `event_guard_no_invariant=0.0373`.
  - `bad_event` @ 25%: `random=0.2669`, `primary=0.2780`, `best_simple=0.2945`, `support_only=0.3408`, `uncertainty_only=0.2806`, `disagreement_only=0.2802`, `event_guard_no_invariant=0.2876` (every judge worse than random).

#### 4.3 Post-Hoc Mechanism Diagnosis *(Explicitly Labeled Exploratory Diagnostic)*
- **Action-support anti-correlation:** On `ensemble_lstm` at 5% coverage, `support_only` achieves `0.0680` FAR on `bad_rmse` (vs. `0.7390` random) yet `0.4710` FAR on `bad_event` (vs. `0.2490` random; `0.4580` vs. `0.2840` on `lstm_world`). Low action distance prioritizes nominal-aeration scenarios where rain and weekend influent shifts induce effluent-limit crossings.
- **Signal poisoning under calibration shift:** Epistemic `uncertainty_only` alone reaches `0.0660` FAR @ 5% and `0.1395` @ 10% on `ensemble_lstm` (`disagreement_only`: `0.1070` / `0.1680`), but dry-only calibration could not foresee rain-split inversion of `support_only` — causing wide seed-to-seed variance in `calibration_selected_candidate_ranker` (5% CI width `0.1695`) and dragging `event_guard_no_invariant` up to `0.1900`/`0.2355`.
- **High-coverage collapse:** Even `uncertainty_only` collapses to worse-than-random (`0.2806` vs. `0.2592`) at 25% coverage, exposing the limitation of global-state uncertainty signals that ignore proximity to decision boundaries.

---

### Section 5: Scope Limits, Non-Claims, and Outlook (~0.5 page)
1. **Explicit Non-Claims:** Does not establish certification of safety, operational deployment readiness, plant-wide validity, high-coverage guarantees, or confirmatory method claims from exploratory Stage A.
2. **Limitations:** Single confirmatory process domain (BSM1); only one architecture family (`lstm_world`, `ensemble_lstm`) passed calibration eligibility; overlapping test windows conditional on 4 dry and 8 rain windows; `bad_event` 5% CI width `0.1695` exceeds the `0.10` precision target.
3. **Outlook (`v4.0`):** Motivates expanding the benchmark to continuous-control safety tasks comparing diverse world-model families (state-space ensembles, shared-encoder latent RSSMs, and non-reconstructive latent JEPAs with safety probes) with event-boundary and latent-space OOD refusal judges (`docs/v4/design.md`).
