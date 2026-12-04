# Selective Counterfactual Simulation

**Do learned dynamical simulators know when to refuse counterfactual rollouts?**

[![CI](https://github.com/esmaeelMhd/selective-counterfactual-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/esmaeelMhd/selective-counterfactual-simulation/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Given a dynamical simulator trained on nominal trajectories, we ask it counterfactual "what if" rollouts under shifted controls and unseen disturbances, score each rollout with a refusal judge, and measure tie-aware **False-Accept Rate (FAR)** at fixed coverages (`5%`, `10%` primary; `25%`, `50%`, `75%` descriptive) on two distinct failure targets:

1. **`bad_rmse`** — standardized full-trajectory error exceeds a calibration-derived threshold.
2. **`bad_event`** — predicted operational limit-violation flags disagree with ground truth.

Across a pre-registered benchmark on the 136-state **BSM1** wastewater treatment plant (10 seeds, 2,000 shifted scenarios/seed; full-state open-loop rollouts evaluated on 5 regulated effluent compliance limits with full-state judge signals withheld), we find two complementary results:

1. **Frozen confirmatory Stage B:** Trajectory-level refusal eliminates **97.8%** of `bad_rmse` false accepts at 5% coverage (**Q1: YES**), yet fails on operational compliance-limit events (**Q2: NO**, **Q3: NO**). Action/input distance (`support_only`) actively backfires on `bad_event` (`0.465` vs. `0.267` random, 2-model mean), and at 25% coverage every Stage B judge underperforms random ranking.
2. **Post-freeze event-aware diagnostic:** Restricting epistemic spread to the 5 regulated effluent peaks (`effluent_uncertainty_only`) cuts `ensemble_lstm` `bad_event` FAR @ 5% from `0.066` to `0.018`, and combining effluent boundary margin with effluent epistemic spread via simultaneous Bonferroni split conformal (`conformal_event_margin`, $\alpha/5$ per channel) cuts it to **`0.002` @ 5%**, **`0.008` @ 10%**, and **`0.077` @ 25%**. Margin alone fails on deterministic `lstm_world` (`0.232`–`0.264` @ 5%). At the simultaneous 90% abstention threshold (`alpha = 0.10`), studentized `ensemble_lstm` keeps **marginal risk** $P(\text{bad\_event} \land \text{accept}) \le 0.10$ on every shift split (`0.021` overall; `0.013` rain + control) while unstudentized `lstm_world` breaks even the marginal bound under rain + control (`0.118`); yet conditional accepted FAR $P(\text{bad\_event} \mid \text{accept})$ still reaches `0.163` (`ensemble_lstm`) and `0.260` (`lstm_world`) under rain + control.

![v3 Stage B BSM1 confirmatory results](docs/v3/figures/stage_b_hero.png)

## Confirmatory Stage B Results (BSM1 — Frozen Protocol)

Provenance: frozen protocol [`docs/v3/protocol.md`](docs/v3/protocol.md) (`protocol_sha256=3c0005b254f6...`), Stage B run commit `692e15a` (on `origin/v3-parallel`; identical tree squash-merged to `main` as `194e3ee`, `git_dirty=False`). Exploratory Stage A ([`results/v3/stage_a/`](results/v3/stage_a/stage_a_report.md)) ran on `2b32516` (`origin/docs/v3-plan`; squash-merged with its outputs to `main` as `c862cc7`, `git_dirty=False`).
Eligible learned models on `judge_calibration_id`: `ensemble_lstm` (`0.1024`), `lstm_world` (`0.1574`) vs. `linear_narx` (`0.2308`) and `hold_last` (`0.8749`); `recurrent_world` (`0.3737`) and `mlp_state_space` (`1.9232`) did not pass eligibility.

| Question | Target | 5% Margin `[95% CI]` | 10% Margin `[95% CI]` | Verdict (`both`) |
|---|---|---:|---:|:---:|
| **Q1** | `bad_rmse` (`bad_share = 0.763`) | `+0.753` `[+0.728, +0.774]` (`97.8%` rel) | `+0.742` `[+0.728, +0.755]` (`97.6%` rel) | **YES** |
| **Q2** | `bad_event` (`bad_share = 0.265`) | `+0.063` `[-0.032, +0.138]` (`23.6%` rel) | `+0.043` `[-0.015, +0.104]` (`15.7%` rel) | **NO** |
| **Q3** | `event_guard_no_invariant` (`ensemble_lstm`) | `-0.002` `[-0.103, +0.100]` vs. primary | `-0.022` `[-0.079, +0.043]` vs. primary | **NO** |

*Note: `bad_event` @ 5% did not meet the pre-registered `0.10` CI-width precision target (`interval_width = 0.1695`, `precision_pass = False` in [`results/v3/stage_b/stage_b_report.md`](results/v3/stage_b/stage_b_report.md)).*

## Post-Freeze Diagnostic: Target-Aligned Event Refusal

Evaluating four event-aware refusal signals on the exact same 10 Stage B seeds and cached BSM1 splits (`results/v3/stage_b_event_aware/`) isolates why global judges failed on `bad_event`:

![Post-freeze event-aware refusal diagnostic on BSM1](docs/v3/figures/stage_b_event_aware.png)

| Model | Refusal Judge (`bad_event`) | FAR @ 5% | FAR @ 10% | FAR @ 25% | FAR @ 50% |
|---|---|---:|---:|---:|---:|
| `ensemble_lstm` | `random_baseline` | `0.249` | `0.258` | `0.259` | `0.261` |
| `ensemble_lstm` | Stage B `support_only` | `0.471` | `0.435` | `0.341` | `0.249` |
| `ensemble_lstm` | Stage B `calibration_selected_candidate_ranker` | `0.188` | `0.214` | `0.262` | `0.283` |
| `ensemble_lstm` | Stage B `uncertainty_only` (136-state) | `0.066` | `0.140` | `0.281` | `0.288` |
| `ensemble_lstm` | `event_margin_only` (boundary distance) | `0.151` | `0.150` | `0.166` | `0.163` |
| `ensemble_lstm` | `event_vote_entropy` (5-member votes) | `0.120` | `0.120` | `0.120` | `0.124` |
| `ensemble_lstm` | `effluent_uncertainty_only` (5 effluent peaks) | `0.018` | `0.026` | `0.130` | `0.232` |
| `ensemble_lstm` | **`conformal_event_margin`** (studentized) | **`0.002`** | **`0.008`** | **`0.077`** | **`0.154`** |
| `lstm_world` | `random_baseline` | `0.284` | `0.285` | `0.275` | `0.272` |
| `lstm_world` | `event_margin_only` (no epistemic spread) | `0.264` | `0.250` | `0.240` | `0.198` |
| `lstm_world` | `conformal_event_margin` (unstudentized) | `0.232` | `0.218` | `0.238` | `0.204` |

Simultaneous 90% split-conformal abstention (Bonferroni $\alpha/5 = 0.02$ per effluent channel, calibrated on dry weather only) guarantees the **marginal** joint risk $P(\text{bad\_event} \land \text{accept}) = \text{coverage} \times \text{FAR} \le \alpha$ only under **exchangeability** between calibration and test scenarios—and **never** bounds the conditional selective risk $P(\text{bad\_event} \mid \text{accept})$. Strict exchangeability does not hold here: calibration pools `dry_id` and `dry_control` (`1.5x–1.8x` aeration) over overlapping 480-step windows (so 1/10 `ensemble_lstm` seeds reaches `0.124` marginal risk even on `dry_holdout`), and rain or stronger control shifts (`1.8x–2.2x`) directly break distributional exchangeability. Empirically, studentized `ensemble_lstm` accepts `25.7%` overall (`53.2%` dry holdout → `9.0%` rain + control) and keeps mean marginal risk below `0.10` across every shift split (`0.021` overall: `0.038` dry holdout, `0.024` dry control, `0.009` rain, `0.013` rain + control), yet conditional FAR still reaches `0.163` under rain + control (`0.071` overall). Unstudentized `lstm_world` accepts `40.5%` overall (`47.1%` rain + control), violating even the `0.10` marginal bound under rain + control (`0.118`; `0.087` overall) with `0.223` overall conditional FAR (`0.408` dry control, `0.260` rain + control). Target-aligned studentized scoring solves *ranking* and empirically keeps mean marginal risk below `0.10` on these shifts, whereas finite-sample guarantees under shift—and control of *conditional* FAR—require shift-aware / selective risk control (e.g., weighted conformal, RCPS, or Learn-Then-Test).

## Experimental Extension (`v4` Track A: Multi-Family World Models)

Alongside the frozen `v3` BSM1 benchmark, the repository includes an additive exploratory Track A spike on `Hopper-v5` ([`docs/v4/design.md`](docs/v4/design.md)) comparing three world-model families (`ensemble_mlp`, shared-encoder `rssm_v4_ensemble`, and non-reconstructive `jepa_latent` with a safety readout probe) under out-of-range action shifts and in-range boundary shifts, with and without 10 distractor oscillators. Both 3-seed CPU spikes pass all four exploratory expansion gates (`G1–G4`, ~32–37 s runtime on CPU; artifacts in `results/v4/hopper_spike/` and `results/v4/hopper_spike_distractors/`).

## Installation & Verification

### Quick Verification (~1–2 min, does not modify tracked files)

Run tests, the custom simulator + refusal example, figure regeneration from committed CSVs, and the frozen protocol checksum:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python examples/custom_model_example.py --output results/local/custom_model_example
python scripts/v3_build_stage_b_figure.py \
  --output results/local/stage_b_hero.png \
  --manifest results/local/stage_b_hero_manifest.json
shasum -a 256 docs/v3/protocol.md   # expected prefix: 3c0005b254f6
```

`results/local/` is gitignored; `v3_build_stage_b_figure.py` also writes `results/local/stage_b_event_aware.png` alongside `--output`.

### Full From-Scratch Reproduction

All commands below write into `results/local/` so the tracked git tree stays clean (Stage B enforces a clean tracked tree to protect frozen provenance):

```bash
# 1. Exploratory Stage A (3 ODE systems, 10 seeds; CPU-only, a few minutes)
python scripts/v3_run.py --config configs/v3/stage_a.yaml --output results/local/stage_a --workers 0

# 2. Confirmatory Stage B + post-freeze event-aware diagnostic (136-state BSM1, 10 seeds, PyTorch)
# Note: `[learned]` installs `timesim` from a pinned GitHub commit (requires git + network).
# BSM1 simulation caches ~7.5 GB in `results/v3/bsm1_stage_b_cache/`; `v3_event_aware_diagnostic.py`
# retrains 60 PyTorch LSTMs across 10 seeds (~14 min on 8 CPU cores with cache; multi-hour without cache).
pip install -e ".[dev,bsm1,learned]"
python scripts/v3_run.py --config configs/v3/stage_b.yaml --output results/local/stage_b --workers 0
python scripts/v3_event_aware_diagnostic.py --output results/local/stage_b_event_aware --workers 0

# 3. Experimental v4 Track A Hopper-v5 spikes (3 seeds; ~1 min on CPU)
pip install -e ".[dev,control,learned]"
python scripts/v4_run.py --config configs/v4/hopper_spike.yaml --output results/local/v4_hopper_spike --workers 0
python scripts/v4_run.py --config configs/v4/hopper_spike_distractors.yaml --output results/local/v4_hopper_spike_distractors --workers 0
```

## Custom Simulator Interface

Implement `SimulatorModel` (see [`examples/custom_model_example.py`](examples/custom_model_example.py)):

```python
class MySimulator:
    model_id = "my_simulator"

    def fit(self, train_batch) -> None: ...
    def predict_rollout(self, initial_state, actions, disturbances, history=None): ...
```

## Repository

| Path | Content |
|---|---|
| `src/scs/systems/` | Dynamical systems: `bsm1` (`bsm2-python`, 136-state plant with influent CSV repair & hydraulic projection), `two_tank`, `cstr`, `heat_exchanger`, and `hopper_safety` (`v4` `Hopper-v5` safety/distractor system) |
| `src/scs/models/` | Simulator & rollout-artifact interfaces, `hold_last`, `linear_narx`, `logistic_event`, `mlp_state_space`, `ensemble_mlp`, `gradient_boosted_narx`, `lstm_world`, `ensemble_lstm`, `recurrent_world`, `rssm_v4`, `jepa_world` |
| `src/scs/validators/` | `v3` refusal signals: `support`, `uncertainty`, `disagreement`, `invariants`, `repair`, `judges` |
| `src/scs/judges/` | `v4` two-tier refusal judge interfaces (`SignalJudge`, `MetaRefusalJudge`, latent OOD & event-margin signals) |
| `src/scs/experiments/` | `v3.py` (frozen Stage A/B runner), `event_aware.py` (post-freeze boundary/conformal diagnostic), `v4.py` (Track A multi-family runner), `registry.py` |
| `src/scs/reports/` | `v3_plots.py` (Stage B hero & event-aware diagnostic figure builders) |
| `configs/v3/`, `configs/v4/` | Stage A/B configs, ODE/BSM1 event thresholds, and `v4` Hopper spike configs |
| `scripts/` | CLI entry points (`v3_run.py`, `v3_bsm1_dataset.py`, `v3_event_aware_diagnostic.py`, `v3_build_stage_b_figure.py`, `v4_run.py`) |
| `docs/v3/`, `docs/v4/` | Frozen `v3` protocol (`protocol.md`, SHA-256 verified), rendered figures, and `v4` Track A design doc (`design.md`) |
| `results/v3/`, `results/v4/` | Committed Stage A, confirmatory Stage B, event-aware diagnostic, and exploratory `v4` Hopper tables |
| `tests/` | Unit, physics, leakage, parallelism, conformal-validity, and `v4` interface/runner tests |

*(Historical `v0`–`v2` files referenced inside frozen [`docs/v3/protocol.md`](docs/v3/protocol.md) are preserved at git tag `archive-v0-v2`.)*

## Limitations

- **Full-state rollout vs. restricted judge signals:** In BSM1, `lstm_world` and `ensemble_lstm` roll out the full 136-dimensional plant state from the true initial state (ignoring `measured_history`); only the refusal judges are restricted from full-state invariant/repair signals, and events are evaluated on the 5 effluent compliance outputs.
- **Single plant & architecture family:** Confirmatory BSM1 evidence rests on one wastewater plant with two eligible models from the same family (`lstm_world`, `ensemble_lstm`), and 2,000 overlapping test windows per seed drawn from 4 independent dry and 8 independent rain 495-minute windows (with ±10% flow/load perturbations).
- **Exploratory vs. confirmatory boundary:** Stage B Q1–Q3 verdicts are pre-registered and frozen; the event-aware boundary/conformal results are post-freeze exploratory diagnostics on the same cached splits.

## Citation

If you use this benchmark or the BSM1 refusal results, cite [`CITATION.cff`](CITATION.cff). MIT License ([`LICENSE`](LICENSE)).
