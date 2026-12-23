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

On these shifts, studentized `ensemble_lstm` accepts `25.7%` of scenarios overall (`53.2%` dry holdout down to `9.0%` rain + control) and keeps mean marginal risk below `0.10` on every split (`0.021` overall: `0.038` dry holdout, `0.024` dry control, `0.009` rain, `0.013` rain + control), though conditional FAR still hits `0.163` under rain + control (`0.071` overall). Unstudentized `lstm_world` accepts `40.5%` overall (`47.1%` rain + control) and exceeds even the `0.10` marginal bound under rain + control (`0.118`; `0.087` overall), with `0.223` overall conditional FAR (`0.408` dry control, `0.260` rain + control).

## Multi-Family Replication & Selective Risk Control Under Shift

To test whether these findings hold outside the LSTM family and whether shift-aware selective risk control can hold conditional FAR $P(\text{bad event} \mid \text{accept}) \le 0.10$ under rain + control shift, we evaluated a second, non-recurrent **Markovian Pre-LayerNorm Residual MLP** family (`res_mlp_world`, `ensemble_res_mlp`, trained with state-input noise `0.05` under the same early-stopping and hydraulic-projection budget) alongside the LSTM family across the same 10 cached BSM1 seeds (`results/v3/stage_b_followup/`). In this and the next section, `random_baseline` is the exact expectation of a random ranking (FAR = `bad_share` at every coverage), and conditional FAR is **pooled over seeds** (total false accepts / total accepts).

![Multi-family event refusal and shift-aware selective risk control on BSM1](docs/v3/figures/stage_b_followup.png)

- **Second qualifying family:** Both `res_mlp_world` (`0.1624 ± 0.0209`) and `ensemble_res_mlp` (`0.1217 ± 0.0061`) beat `linear_narx` (`0.2308`) and `hold_last` (`0.8749`) on `judge_calibration_id` standardized RMSE (with `ensemble_res_mlp` achieving lower `judge_calibration_control` RMSE than `ensemble_lstm`: `0.4147` vs. `0.5604`).
- **Mechanism replicates across families:** Without epistemic spread, `event_margin_only` backfires on `ensemble_res_mlp` (`0.592` FAR @ 5% vs. `0.306` random) and `res_mlp_world` (`0.751` @ 5% vs. `0.331` random). Studentizing boundary margin by 5-member effluent spread (`studentized_event_margin`) cuts `bad_event` FAR to **`0.026` @ 5%**, **`0.058` @ 10%**, and **`0.104` @ 25%** on `ensemble_res_mlp` (and **`0.001` / `0.007` / `0.074`** on `ensemble_lstm`). It is not the best judge everywhere: on `ensemble_res_mlp`, global 136-state `uncertainty_only` is slightly better at 5% (`0.017`).
- **Why binary-event RCPS and LTT fail under boundary shift:** On dry calibration, effluent peaks lie far from compliance limits (`cal_bad = 0.031` for `ensemble_lstm`, `0.050` for `ensemble_res_mlp`; `0.005` on `cal_id`), so binary-event `rcps_marginal`, `ltt_conditional_fsd`, and `ltt_conditional_bonf` certify `91%–99%` coverage and suffer `0.253–0.300` pooled conditional FAR (`10/10` seeds violate $\alpha = 0.10$). Continuous residual conformal avoids this by calibrating physical peak errors $|M_j - \hat{M}_j|/s_j$ and propagating intervals across each limit $L_j$.
- **Shift-aware calibration mostly buys safety by abstaining ($\alpha = 0.10, \delta = 0.10$):** Cross-fitted weighted conformal (`weighted_split_conformal`; density ratios logistic in standardized exogenous covariates and their squares) reaches pooled conditional FAR `0.039` (LSTM) and `0.001` (ResMLP), but only at `8.6%` / `4.9%` coverage: it accepts almost nothing on any shifted split and nothing at all under rain + control. Importance-weighted binary LTT (`weighted_ltt_fsd`) accepts nothing on pooled test data. Coverage-adaptive supremum conformal (`coverage_adaptive_conformal`, picking the largest rank $\alpha' = k/(n_{\text{cal}}+1) \le \alpha$ satisfying $\alpha' \le \alpha \cdot \widehat{\text{cov}}_{\text{test}}(\alpha')$ from unlabeled test predictions) keeps pooled conditional FAR below `0.10` on every split where it accepts anything. It is not a per-seed guarantee: 1–3 seeds per split still exceed `0.10`, and several splits are covered by only a subset of seeds (counts below).

Cells are mean coverage / pooled conditional FAR; `(k/10)` marks splits where only `k` seeds accepted anything; `abs.` = no accepts on any seed.

| Model | Calibrator (`alpha = 0.10`) | All | Dry holdout | Dry control | Rain | Rain + control |
|---|---|---:|---:|---:|---:|---:|
| `ensemble_lstm` | `rcps_marginal` (binary) | `98.6%` / `0.255` | `99.1%` / `0.316` | `98.5%` / `0.285` | `98.5%` / `0.177` | `98.4%` / `0.240` |
| `ensemble_lstm` | `ltt_conditional_fsd` (binary) | `98.6%` / `0.255` | `99.1%` / `0.316` | `98.5%` / `0.285` | `98.5%` / `0.177` | `98.4%` / `0.240` |
| `ensemble_lstm` | `bonferroni_split_conformal` | `25.7%` / `0.081` | `53.2%` / `0.071` | `26.0%` / `0.091` | `14.6%` / `0.059` | `9.0%` / `0.140` |
| `ensemble_lstm` | `weighted_split_conformal` | `8.6%` / `0.039` | `0.6%` / `0.031` (7/10) | `0.0%` / `0.000` (2/10) | `2.0%` / `0.000` | `0.0%` / `abs.` |
| `ensemble_lstm` | **`coverage_adaptive_conformal`** | **`19.0%` / `0.061`** | **`51.9%` / `0.079`** | **`19.7%` / `0.086` (6/10)** | **`8.1%` / `0.022` (7/10)** | **`0.0%` / `abs.`** |
| `ensemble_res_mlp` | `ltt_conditional_fsd` (binary) | `97.3%` / `0.298` | `97.4%` / `0.201` | `94.4%` / `0.525` | `99.2%` / `0.219` | `98.1%` / `0.258` |
| `ensemble_res_mlp` | `bonferroni_split_conformal` | `16.2%` / `0.088` | `29.8%` / `0.003` | `0.3%` / `0.000` (3/10) | `21.8%` / `0.132` | `13.0%` / `0.210` |
| `ensemble_res_mlp` | `weighted_split_conformal` | `4.9%` / `0.001` | `0.5%` / `0.000` (7/10) | `0.0%` / `0.000` (1/10) | `1.9%` / `0.000` | `0.0%` / `abs.` |
| `ensemble_res_mlp` | **`coverage_adaptive_conformal`** | **`5.0%` / `0.017` (4/10)** | **`19.2%` / `0.001` (7/10)** | **`0.0%` / `abs.`** | **`10.2%` / `0.063` (5/10)** | **`3.3%` / `0.042` (1/10)** |

Unstudentized single models fail differently under `coverage_adaptive_conformal`: `res_mlp_world` accepts in 4/10 seeds at `0.247` pooled conditional FAR overall (`0.301` under rain + control) because coverage does not shrink under shift without epistemic spread, while `lstm_world` abstains on every split except 1 rain seed (`0.818`).

## Multi-Domain Partially-Observed Suite (UVa/Padova T1D & PyBaMM Battery)

To test whether these conclusions generalize beyond one wastewater plant and beyond full-state rollouts / overlapping windows, we extended the benchmark (`scripts/v3_multidomain_run.py`, 10 seeds, 1,200 independent non-overlapping test episodes/seed per domain, history-conditioned models) to two additional physical domains with genuine partial observability and mixed upper/lower operational safety limits:

1. **UVa/Padova 2008 Type 1 Diabetes (`uva_padova`, `results/v3/uva_padova/`)**: 13-state physiological ODE with **1D CGM glucose observed** (12 hidden compartments) + 60-min observed history and known pump settings, disjoint held-out virtual patients (`12` train vs. `12` unseen patients), counterfactual under-/over-bolusing and heavy-meal shifts, and ADA thresholds (`< 70` hypo, `> 180 mg/dL` hyper) applied to the **CGM (subcutaneous) glucose trace**, not plasma glucose.
2. **PyBaMM Li-Ion SPMe Battery (`pybamm_battery`, `results/v3/pybamm_battery/`)**: coupled PDE + lumped-thermal Chen2020 NMC811/Graphite cell with **3D `[V, T, eta_sep]` observed** (hidden radial/electrolyte lithium diffusion, hidden initial SOC, and unobserved contact-resistance aging) + 5-min pre-pulse history, counterfactual multistage fast-charge and cold-ambient/aged-cell shifts, and electrochemical limits (`max V > 4.20 V`, `max T > 313.15 K`, `min eta_sep < 0.0 V` lithium plating).

![Cross-domain benchmark across BSM1, UVa/Padova T1D, and PyBaMM SPMe](docs/v3/figures/multidomain_summary.png)

| Domain | Eligibility (`id_rmse`: `linear_narx` → `ens_lstm` / `ens_res_mlp`) | Ranking FAR @ 5% (`ens_lstm`: `rand` → `support` / `unc` / `stud_margin`) | Pooled Cond. FAR @ `alpha=0.10` (`ens_lstm`: `RCPS` / `LTT` / `Bonf` / `Weighted` / `Cov-Adapt`) |
|---|---|---|---|
| **BSM1 Wastewater** (full 136D) | `0.2308` → **`0.1024`** / **`0.1217`** | `0.257` → `0.471` / `0.066` / **`0.001`** | `0.255` / `0.255` / `0.081` / `0.039` (`9%`) / `0.061` (`19%`) |
| **UVa/Padova T1D** (1D CGM + 60m hist) | `0.5426` → **`0.2622`** / **`0.3103`** | `0.328` → `0.313` / `0.178` / **`0.118`** | `0.278` / `0.253` / `0.141` / `0.127` (`8%`) / `abs.` (`0%`, every split) |
| **PyBaMM SPMe** (3D PDE + 5m hist) | `0.2969` → **`0.1752`** / **`0.1855`** | `0.195` → `0.133` / `0.157` / **`0.013`** | `0.102` / `0.074` / `0.042` / **`0.007`** (`8%`) / `0.045` (`1.5%`) |

Key cross-domain findings (10 seeds, both architecture families eligible on all 3 domains):
- **Event-aligned margins beat global signals, but the studentized variant is not uniformly best.** Against the exact random baseline, `studentized_event_margin` cuts 5% FAR by `64%–99.6%` on `ensemble_lstm` and `56%–94%` on `ensemble_res_mlp`. Unstudentized `event_margin_only` is better on UVa/Padova `ensemble_res_mlp` (`0.060` vs. `0.153`) and PyBaMM `ensemble_lstm` (`0.000` vs. `0.013`). Global `uncertainty_only` trails the studentized margin except on BSM1 `ensemble_res_mlp`. `support_only` backfires only on BSM1 (`0.471` vs. `0.257`); on UVa/Padova it sits near random (`0.313` vs. `0.328`).
- **Binary PAC (`RCPS`, `LTT`) breaks under shift on all 3 domains**, reaching pooled conditional FAR `0.253–0.300` on BSM1, `0.338–0.460` under UVa/Padova dosing/combined shift, and `0.259–0.263` on PyBaMM `fast_charge` (`ensemble_res_mlp`).
- **No calibrator holds conditional FAR under shift at useful coverage.** Bonferroni conformal holds pooled conditional FAR below `0.10` only on PyBaMM (`0.042` / `0.071`) and BSM1 pooled data, not on UVa/Padova (`0.141` / `0.146`). Where shift is first-moment observable (`domain_auc > 0.98`: BSM1 `rain_control`, PyBaMM `cold_aged` / `cold_fast_charge`, UVa/Padova `patient_meal_shift` / `combined_shift`), `weighted_split_conformal` mostly abstains. The few accepts it makes are sometimes wrong (UVa/Padova `ensemble_res_mlp`: `26` and `15` accepts at `0.46` / `0.47` pooled conditional FAR). Even with quadratic density-ratio features, UVa/Padova `dosing_shift` (`0.25–0.5x` and `1.6–2.2x` bolus around nominal) stays nearly invisible (`domain_auc = 0.569`), because none of the 9 exogenous covariates encodes insulin dosed relative to the carb ratio. Weighted and Bonferroni conformal then reach `0.257–0.336` pooled conditional FAR despite marginal risk `<= 0.052`. `coverage_adaptive_conformal` abstains on **every** UVa/Padova split, including the in-distribution `id_holdout`, so its `0` violations there carry no information.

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

`results/local/` is gitignored; `v3_build_stage_b_figure.py` also writes `stage_b_event_aware.png`, `stage_b_followup.png`, and `multidomain_summary.png` next to `--output`.

### Full Runs

All commands write to `results/local/` so the git tree stays clean (the BSM1 benchmark runner refuses to run on a dirty tree):

```bash
# 1. ODE systems (two_tank, cstr, heat_exchanger; 10 seeds, CPU-only, a few minutes)
python scripts/v3_run.py --config configs/v3/stage_a.yaml --output results/local/stage_a --workers 0

# 2. BSM1 benchmark + follow-ups (136 states, 10 seeds, PyTorch)
# `[learned]` installs `timesim` from a pinned GitHub commit (requires git + network).
# BSM1 simulation caches ~7.5 GB in `results/v3/bsm1_stage_b_cache/`; the follow-up scripts
# retrain across 10 seeds (~14-25 min on 8 CPU cores with cache; multi-hour without).
pip install -e ".[dev,bsm1,learned]"
python scripts/v3_run.py --config configs/v3/stage_b.yaml --output results/local/stage_b --workers 0
python scripts/v3_event_aware_diagnostic.py --output results/local/stage_b_event_aware --workers 0
python scripts/v3_multidomain_run.py --systems bsm1 --output-root results/local --workers 0   # multi-family + selective risk

# 3. Multi-domain partially-observed suite: UVa/Padova T1D & PyBaMM Li-ion SPMe (10 seeds)
pip install -e ".[dev,learned,battery]"
python scripts/v3_multidomain_run.py --systems uva_padova pybamm_battery --output-root results/local --workers 0
```

*Provenance:* Committed BSM1 results (`results/v3/stage_b/`) were generated from [`docs/v3/protocol.md`](docs/v3/protocol.md) (`sha256=3c0005b254f6...`) on commit `692e15a` (`origin/v3-parallel`; identical tree squash-merged to `main` as `194e3ee`, `git_dirty=False`). Committed ODE results (`results/v3/stage_a/`) ran on `2b32516` (`origin/docs/v3-plan`; squash-merged with its outputs as `c862cc7`, `git_dirty=False`). Post-freeze BSM1 follow-up and multi-domain outputs (`results/v3/stage_b_followup/`, `results/v3/uva_padova/`, `results/v3/pybamm_battery/`) were rescored on `b7b2eb5` (`git_dirty=False`) from the cached model rollouts of the original `20ef766` / `80ea7e5` runs. Eligibility, every non-random ranking judge, and the six unweighted calibrators reproduce those runs exactly. Older `v0`–`v2` files referenced inside `docs/v3/protocol.md` are kept at tag `archive-v0-v2`.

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
| `src/scs/systems/` | `bsm1` (136-state plant via `bsm2-python`), `uva_padova` (13-state T1D ODE, 1D CGM), `pybamm_battery` (SPMe Li-ion PDE, 3D `[V,T,eta]`), `two_tank`, `cstr`, `heat_exchanger` |
| `src/scs/models/` | Simulator interfaces and models (with optional history conditioning for partial observability: `hold_last`, `linear_narx`, `mlp_state_space`, `ensemble_mlp`, `gradient_boosted_narx`, `lstm_world`, `ensemble_lstm`, `res_mlp_world`, `ensemble_res_mlp`, `recurrent_world`) |
| `src/scs/validators/` | Refusal signals (`support`, `uncertainty`, `disagreement`, `invariants`, `repair`, `judges`) |
| `src/scs/experiments/` | Benchmark runners (`v3.py` frozen Stage A/B, `event_aware.py`, `selective_risk.py` calibrators, `multidomain.py` post-freeze runner for all 3 domains, `registry.py`) |
| `src/scs/reports/` | Figure builders (`v3_plots.py`) |
| `configs/`, `scripts/` | Experiment configs and CLI entry points |
| `docs/v3/`, `results/v3/` | Pre-registered BSM1 protocol, figures, and committed ODE/BSM1 results |
| `tests/` | Unit, physics, split-leakage, parallelism, and conformal/selective-risk validity tests |

## Limitations

- In BSM1, learned models roll out the full 136-state plant from the true initial state over 2,000 overlapping test windows per seed drawn from 4 dry and 8 rain 495-minute windows; only the refusal judges omit full-state invariant/repair signals. The `uva_padova` and `pybamm_battery` domains remove both limitations (genuine 1D/3D partial observability with history conditioning and 1,200 independent non-overlapping episodes per seed), though all three domains are physics simulators rather than real plant hardware.
- Only the Stage B BSM1 evaluation (`results/v3/stage_b/`) was pre-registered; the event-aligned (`results/v3/stage_b_event_aware/`), BSM1 follow-up (`results/v3/stage_b_followup/`), and multi-domain (`results/v3/uva_padova/`, `results/v3/pybamm_battery/`) benchmarks are post-freeze extensions. `coverage_adaptive_conformal` uses plug-in unlabeled test coverage to target conditional FAR and is not a distribution-free finite-sample guarantee under arbitrary shift. Density-ratio weighting only sees shifts its covariates encode: UVa/Padova `dosing_shift` stays nearly invisible (`domain_auc = 0.569`) even with quadratic features, because no covariate encodes insulin dosed relative to the carb ratio.
- Per-split rows of `weighted_split_conformal`, `coverage_adaptive_conformal`, and `weighted_ltt_fsd` are calibrated transductively on each test split's unlabeled covariates/predictions, so they assume each test batch's shift regime is known. Only the pooled `all` rows avoid that assumption.
- The pre-registered Stage B tables (and the event-aligned table, which reuses Stage B's random rows for comparability) measure margins against one seeded random permutation, as the protocol specifies. Post-freeze tables use the exact random expectation (`bad_share`).

## Citation

If you use this benchmark or results, cite [`CITATION.cff`](CITATION.cff). MIT License ([`LICENSE`](LICENSE)).
