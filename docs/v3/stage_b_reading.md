# v3 Confirmatory Stage B Reading (BSM1)

> **Status:** Draft confirmatory reading grounded strictly in `results/v3/stage_b/stage_b_report.md` and `results/v3/stage_b/stage_b_results.csv` under the frozen rules of `docs/v3/protocol.md`. Per `docs/v3/plan.md`, final wording and paper claims are reviewed and signed off by the author.

![v3 Stage B BSM1 confirmatory risk-coverage and decision margins](figures/stage_b_hero.png)

## Provenance

- **Protocol:** `docs/v3/protocol.md` (frozen commit `9efe881`)
- **Config:** `configs/v3/stage_b.yaml` (`protocol_frozen: true`)
- **Run commit:** `692e15ae6f9f5c664439519cb959485372a16335` (`git_dirty: False`, tree-identical to `main` `194e3ee`)
- **Protocol SHA-256:** `3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9`
- **Confirmatory scale:** 10 seeds (`0–9`), 4 shifted test splits (`dry_holdout`, `dry_control` `1.8x–2.2x`, `rain`, `rain_control`), 2,000 test scenarios per seed and model.

---

## 1. Model Eligibility (Calibration-Only `judge_calibration_id`)

Under the frozen calibration-only eligibility gate (mean standardized non-constant state RMSE on `judge_calibration_id` strictly below both `hold_last` and `linear_narx`):

| Model | `judge_calibration_id` Standardized RMSE | Eligible |
|---|---:|:---:|
| `ensemble_lstm` (5 members) | `0.1024` | **True** |
| `lstm_world` | `0.1574` | **True** |
| `linear_narx` (baseline) | `0.2308` | False |
| `recurrent_world` (RSSM) | `0.3737` | False |
| `hold_last` (baseline) | `0.8749` | False |
| `mlp_state_space` | `1.9232` | False |

Both eligible learned models belong to the LSTM architecture family. Zero test rows are degenerate (`0`) and zero eligible models are thin (`0`).

---

## 2. Confirmatory Verdicts (Q1, Q2, Q3)

Frozen decision rule (`coverage_rule: both`): a "yes" requires absolute FAR reduction `>= 0.05`, relative FAR reduction `>= 0.10`, and lower 95% seed-level bootstrap CI `> 0` at **both** `5%` and `10%` primary coverages.

| ID | Question | 5% Margin `[95% CI]` | 10% Margin `[95% CI]` | Confirmatory Verdict |
|---|---|---:|---:|:---:|
| **Q1** | Refusal reduces `bad_rmse` FAR vs. random (`bad_share = 0.7626`) | `+0.7530` `[0.7277, 0.7740]` (`97.8%` rel) | `+0.7423` `[0.7280, 0.7554]` (`97.6%` rel) | **YES** |
| **Q2** | Same signals reduce `bad_event` FAR vs. random (`bad_share = 0.2654`) | `+0.0628` `[-0.0319, +0.1375]` (`23.6%` rel) | `+0.0425` `[-0.0154, +0.1041]` (`15.7%` rel) | **NO** |
| **Q3** | `event_guard_no_invariant` beats primary & best calibration simple baseline on `bad_event` (`ensemble_lstm`, `room_for_q3 = True`) | `-0.0020` vs. primary `[-0.1029, +0.1001]` / `-0.0040` vs. simple `[-0.1064, +0.1051]` | `-0.0220` vs. primary `[-0.0794, +0.0427]` / `+0.0045` vs. simple `[-0.0655, +0.0840]` | **NO (genuine failure, not ceiling)** |

**Summary reading:** Stage B confirms the core `v2`/`v3` hypothesis (**Q1 = Yes, Q2 = No, Q3 = No**). Standard trajectory-level refusal signals eliminate nearly all high-RMSE rollouts at low coverage, yet fail to reliably reduce false accepts on operational effluent compliance-limit disagreements — and the pre-registered event guard fails to improve over either baseline despite ample room above zero (`room_for_q3 = True` at both primary coverages).

---

## 3. Post-Hoc Diagnostics *(Exploratory Only — Does Not Alter Q1–Q3)*

Inspecting per-judge and per-model breakdowns in `results/v3/stage_b/stage_b_results.csv` exposes a clear mechanism for why `bad_event` refusal failed:

1. **Action/input distance (`support_only`) is strongly anti-correlated with `bad_event`:**
   - On `ensemble_lstm` at 5% coverage, `support_only` achieves `0.0680` FAR on `bad_rmse` (vs. `0.7390` random), yet **`0.4710` FAR on `bad_event`** (nearly 2x worse than `0.2490` random; `0.4580` vs. `0.2840` on `lstm_world`).
   - Low action distance prioritizes nominal-aeration scenarios where unseen rain and weekend influent shifts induce total-nitrogen effluent-limit crossings.
2. **Dry-calibration shift poisoned both `calibration_selected_candidate_ranker` and `event_guard_no_invariant`:**
   - Native epistemic `uncertainty_only` alone on `ensemble_lstm` reached `0.0660` FAR @ 5% and `0.1395` @ 10% (vs. `0.2490` / `0.2580` random), and `disagreement_only` reached `0.1070` / `0.1680`.
   - Because `event_guard_no_invariant` takes the maximum calibration-percentile rank over `(support, uncertainty, disagreement)`, including `support_only` dragged the guard's FAR up to `0.1900` (5%) and `0.2355` (10%).
   - Similarly, calibrating the primary ranker on dry-weather control shifts without rain caused high seed-to-seed selection variance (producing 5% `bad_event` CI width `0.1695`, above the `0.10` precision target, and negative margins on seeds `2, 3, 4, 5`).
3. **Complete collapse at higher coverage (descriptive `25%`):**
   - At 25% coverage on `bad_event`, **every tested judge** performs worse than random (`0.2669`): `primary = 0.2780`, `best_simple = 0.2945`, `support_only = 0.3408`, `uncertainty_only = 0.2806`, `disagreement_only = 0.2802`, `event_guard_no_invariant = 0.2876` — even while those same signals still cut `bad_rmse` FAR from `0.7610` down to `0.0373–0.1817`.

---

## 4. Limitations & Non-Claims

- **Precision note:** `bad_rmse` 5% CI width (`0.0463`) passes the `0.10` precision bar, whereas `bad_event` 5% CI width (`0.1695`) does not (`precision_pass = False`) due to seed-level calibration-selection variance.
- **Architectural & domain scope:** Confirmatory evidence rests on one partially observed physical plant (BSM1) with two eligible models from a single family (LSTM) and overlapping test windows conditional on 4 independent dry and 8 independent rain 495-minute windows.
- **Explicit non-claims:** This benchmark does not establish certification of safety, operational deployment readiness, plant-wide validity, high-coverage guarantees, or any confirmatory method claim from exploratory Stage A.
