# Selective Counterfactual Simulation

**Do learned dynamical simulators know when to refuse counterfactual rollouts?**

[![CI](https://github.com/esmaeelMhd/selective-counterfactual-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/esmaeelMhd/selective-counterfactual-simulation/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Given a dynamical simulator trained on nominal trajectories, we query it on counterfactual rollouts under shifted controls and unseen disturbances, score each rollout with a refusal judge, and measure tie-aware **False-Accept Rate (FAR)** at fixed coverages (`5%`, `10%`, `25%`, `50%`, `75%`) on two failure targets:

- `bad_rmse`: standardized full-trajectory error exceeds a calibration-derived threshold.
- `bad_event`: predicted operational limit-violation flags disagree with ground truth.

On the 136-state **BSM1** wastewater treatment plant (10 seeds, 2,000 shifted scenarios per seed, evaluated on 5 regulated effluent limits with full-state judge signals withheld), refusal behavior splits sharply by target:

- Trajectory-level refusal cuts `bad_rmse` false accepts by **97.8%** at 5% coverage, yet fails on operational compliance events (`bad_event`). Action/input distance (`support_only`) does worse than random on `bad_event` (`0.465` vs. `0.267`, 2-model mean), and at 25% coverage every general-purpose judge underperforms random ranking.
- Scoring uncertainty directly on the 5 regulated effluent peaks (`effluent_uncertainty_only`) cuts `ensemble_lstm` `bad_event` FAR at 5% from `0.066` to `0.018`. Combining boundary margin with epistemic spread via simultaneous Bonferroni split conformal (`conformal_event_margin`, $\alpha/5$ per channel) brings it to **`0.002` @ 5%**, **`0.008` @ 10%**, and **`0.077` @ 25%**, while margin alone fails on deterministic `lstm_world`.

![BSM1 benchmark results](docs/v3/figures/stage_b_hero.png)

## BSM1 Benchmark Results

The main BSM1 evaluation was pre-registered in [`docs/v3/protocol.md`](docs/v3/protocol.md) (`results/v3/stage_b/`). Two learned models beat the `linear_narx` (`0.2308`) and `hold_last` (`0.8749`) RMSE baselines on `judge_calibration_id` and qualified for evaluation: `ensemble_lstm` (`0.1024`) and `lstm_world` (`0.1574`). `recurrent_world` (`0.3737`) and `mlp_state_space` (`1.9232`) did not qualify.

| Question | Target | 5% Margin `[95% CI]` | 10% Margin `[95% CI]` | Pass (`5% & 10%`) |
|---|---|---:|---:|:---:|
| **Q1** | `bad_rmse` (`bad_share = 0.763`) | `+0.753` `[+0.728, +0.774]` (`97.8%` rel) | `+0.742` `[+0.728, +0.755]` (`97.6%` rel) | **YES** |
| **Q2** | `bad_event` (`bad_share = 0.265`) | `+0.063` `[-0.032, +0.138]` (`23.6%` rel) | `+0.043` `[-0.015, +0.104]` (`15.7%` rel) | **NO** |
| **Q3** | `event_guard_no_invariant` (`ensemble_lstm`) | `-0.002` `[-0.103, +0.100]` vs. primary | `-0.022` `[-0.079, +0.043]` vs. primary | **NO** |

The 95% CI width for `bad_event` at 5% coverage is `0.170` (`0.1695`), wider than the `0.10` precision target in [`stage_b_report.md`](results/v3/stage_b/stage_b_report.md).

## Event-Aligned Refusal (Follow-Up)

To isolate why global trajectory judges failed on `bad_event`, we evaluated four event-aligned refusal signals on the same 10 seeds and cached BSM1 splits (`results/v3/stage_b_event_aware/`):

![Event-aligned refusal on BSM1](docs/v3/figures/stage_b_event_aware.png)

| Model | Refusal Judge (`bad_event`) | FAR @ 5% | FAR @ 10% | FAR @ 25% | FAR @ 50% |
|---|---|---:|---:|---:|---:|
| `ensemble_lstm` | `random_baseline` | `0.249` | `0.258` | `0.259` | `0.261` |
| `ensemble_lstm` | `support_only` (baseline) | `0.471` | `0.435` | `0.341` | `0.249` |
| `ensemble_lstm` | `calibration_selected_candidate_ranker` (baseline) | `0.188` | `0.214` | `0.262` | `0.283` |
| `ensemble_lstm` | `uncertainty_only` (136-state) | `0.066` | `0.140` | `0.281` | `0.288` |
| `ensemble_lstm` | `event_margin_only` (boundary distance) | `0.151` | `0.150` | `0.166` | `0.163` |
| `ensemble_lstm` | `event_vote_entropy` (5-member votes) | `0.120` | `0.120` | `0.120` | `0.124` |
| `ensemble_lstm` | `effluent_uncertainty_only` (5 effluent peaks) | `0.018` | `0.026` | `0.130` | `0.232` |
| `ensemble_lstm` | **`conformal_event_margin`** (studentized) | **`0.002`** | **`0.008`** | **`0.077`** | **`0.154`** |
| `lstm_world` | `random_baseline` | `0.284` | `0.285` | `0.275` | `0.272` |
| `lstm_world` | `event_margin_only` (no epistemic spread) | `0.264` | `0.250` | `0.240` | `0.198` |
| `lstm_world` | `conformal_event_margin` (unstudentized) | `0.232` | `0.218` | `0.238` | `0.204` |

### Marginal Risk vs. Conditional FAR

Simultaneous 90% split-conformal abstention (Bonferroni $\alpha/5 = 0.02$ per effluent channel, calibrated on dry weather only) bounds the marginal joint risk $P(\text{bad event} \land \text{accept}) = \text{coverage} \times \text{FAR} \le \alpha$ under exchangeability. It does not bound the conditional FAR $P(\text{bad event} \mid \text{accept})$. Strict exchangeability also does not hold on BSM1: calibration mixes `dry_id` and `dry_control` (`1.5x–1.8x` aeration) over overlapping 480-step windows (so 1/10 `ensemble_lstm` seeds reaches `0.124` marginal risk even on `dry_holdout`), and rain or stronger control shifts (`1.8x–2.2x`) shift the test distribution further.

On these shifts, studentized `ensemble_lstm` accepts `25.7%` of scenarios overall (`53.2%` dry holdout down to `9.0%` rain + control) and keeps mean marginal risk below `0.10` on every split (`0.021` overall: `0.038` dry holdout, `0.024` dry control, `0.009` rain, `0.013` rain + control), though conditional FAR still hits `0.163` under rain + control (`0.071` overall). Unstudentized `lstm_world` accepts `40.5%` overall (`47.1%` rain + control) and exceeds even the `0.10` marginal bound under rain + control (`0.118`; `0.087` overall), with `0.223` overall conditional FAR (`0.408` dry control, `0.260` rain + control). Target-aligned studentized scoring fixes ranking, while formal guarantees under shift and control of conditional FAR require shift-aware or selective risk control (e.g., weighted conformal, RCPS, or Learn-Then-Test).

## Setup & Reproduction

### Quick Check (~1–2 min, leaves tracked files untouched)

Run the test suite, custom-model example, figure rebuild from committed CSVs, and protocol checksum:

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

`results/local/` is gitignored; `v3_build_stage_b_figure.py` also writes `results/local/stage_b_event_aware.png` next to `--output`.

### Full Runs

All commands write to `results/local/` so the git tree stays clean (the BSM1 benchmark runner refuses to run on a dirty tree):

```bash
# 1. ODE systems (two_tank, cstr, heat_exchanger; 10 seeds, CPU-only, a few minutes)
python scripts/v3_run.py --config configs/v3/stage_a.yaml --output results/local/stage_a --workers 0

# 2. BSM1 benchmark + event-aligned follow-up (136 states, 10 seeds, PyTorch)
# `[learned]` installs `timesim` from a pinned GitHub commit (requires git + network).
# BSM1 simulation caches ~7.5 GB in `results/v3/bsm1_stage_b_cache/`; the event-aligned
# script retrains 60 LSTMs across 10 seeds (~14-20 min on 8 CPU cores with cache; multi-hour without).
pip install -e ".[dev,bsm1,learned]"
python scripts/v3_run.py --config configs/v3/stage_b.yaml --output results/local/stage_b --workers 0
python scripts/v3_event_aware_diagnostic.py --output results/local/stage_b_event_aware --workers 0
```

*Provenance:* Committed BSM1 results (`results/v3/stage_b/`) were generated from [`docs/v3/protocol.md`](docs/v3/protocol.md) (`sha256=3c0005b254f6...`) on commit `692e15a` (`origin/v3-parallel`; identical tree squash-merged to `main` as `194e3ee`, `git_dirty=False`). Committed ODE results (`results/v3/stage_a/`) ran on `2b32516` (`origin/docs/v3-plan`; squash-merged with its outputs as `c862cc7`, `git_dirty=False`). Older `v0`–`v2` files referenced inside `docs/v3/protocol.md` are kept at tag `archive-v0-v2`.

## Custom Simulator Interface

Implement `SimulatorModel` (see [`examples/custom_model_example.py`](examples/custom_model_example.py)):

```python
class MySimulator:
    model_id = "my_simulator"

    def fit(self, train_batch) -> None: ...
    def predict_rollout(self, initial_state, actions, disturbances, history=None): ...
```

## Repository Layout

| Path | Content |
|---|---|
| `src/scs/systems/` | `bsm1` (136-state plant via `bsm2-python`), `two_tank`, `cstr`, `heat_exchanger`, and `hopper_safety` |
| `src/scs/models/` | Simulator interfaces and models (`hold_last`, `linear_narx`, `mlp_state_space`, `ensemble_mlp`, `gradient_boosted_narx`, `lstm_world`, `ensemble_lstm`, `recurrent_world`, `rssm_v4`, `jepa_world`) |
| `src/scs/validators/` | Refusal signals (`support`, `uncertainty`, `disagreement`, `invariants`, `repair`, `judges`) |
| `src/scs/judges/` | Modular refusal judges (latent OOD, event-margin, calibration rankers) |
| `src/scs/experiments/` | Benchmark runners (`v3.py`, `event_aware.py`, `v4.py`, `registry.py`) |
| `src/scs/reports/` | Figure builders (`v3_plots.py`) |
| `configs/`, `scripts/` | Experiment configs and CLI entry points |
| `docs/v3/`, `results/v3/` | Pre-registered BSM1 protocol, figures, and committed ODE/BSM1 results |
| `tests/` | Unit, physics, split-leakage, parallelism, and conformal-validity tests |

Early continuous-control experiments on `Hopper-v5` (`ensemble_mlp`, `rssm_v4_ensemble`, `jepa_latent`) live under `configs/v4/`, `docs/v4/`, and `results/v4/`.

## Limitations

- In BSM1, `lstm_world` and `ensemble_lstm` roll out the full 136-state plant from the true initial state (ignoring `measured_history`); only the refusal judges are restricted from full-state invariant/repair signals, and events are evaluated on the 5 effluent outputs.
- BSM1 evidence rests on one plant, two qualifying models from the same LSTM family, and 2,000 overlapping test windows per seed drawn from 4 independent dry and 8 independent rain 495-minute windows (with ±10% flow/load perturbations).
- The main BSM1 evaluation (`results/v3/stage_b/`) was pre-registered; the event-aligned and conformal results (`results/v3/stage_b_event_aware/`) are follow-up analyses on the same cached splits.

## Citation

If you use this benchmark or results, cite [`CITATION.cff`](CITATION.cff). MIT License ([`LICENSE`](LICENSE)).
