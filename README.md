# Selective Counterfactual Simulation Benchmark

A benchmark for testing whether learned dynamical simulators know when to refuse counterfactual predictions.

Plug in a simulator, run OOD/intervention scenarios, and compare false-accept rate versus coverage.

**Current status:** this is a benchmark prototype with narrow synthetic evidence. It is not a safety tool, product-ready digital twin, or claim of general simulator reliability.

[![CI](https://github.com/esmaeelMhd/selective-counterfactual-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/esmaeelMhd/selective-counterfactual-simulation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

> **`v3.0` Pre-Registered Confirmatory Result (BSM1, 136-state partially observed plant, 10 seeds, 2,000 shifted scenarios/seed):** Calibrated refusal cuts average trajectory-error (`bad_rmse`) false accepts by **97.8%** at 5% coverage (**Q1: Yes**), yet fails on operational effluent compliance-limit events (**Q2: No**, **Q3: No** with `room_for_q3 = True`).

![v3 Stage B BSM1 confirmatory results](docs/v3/figures/stage_b_hero.png)

## What this is

Selective Counterfactual Simulation evaluates **selective refusal (abstention)** for learned dynamical simulators under out-of-distribution control and disturbance shifts. Given an initial state (plus optional measured history) and a counterfactual control/disturbance sequence, a simulator generates an open-loop rollout, refusal judges assign risk scores, and performance is measured by tie-aware **False-Accept Rate (FAR)** at fixed coverages (`5%`, `10%` primary; `25%`, `50%`, `75%` descriptive) on two separate targets:

1. **`bad_rmse`:** per-scenario standardized trajectory error exceeds a calibration-derived threshold.
2. **`bad_event`:** predicted operational limit-violation flags disagree with ground truth.

**v3.0 Confirmatory Headline (BSM1, 136-state partially observed wastewater plant, 10 seeds, 2,000 shifted scenarios/seed):**
Under the frozen pre-registered protocol ([`docs/v3/protocol.md`](docs/v3/protocol.md)), calibrated refusal cuts `bad_rmse` FAR by **97.8%** at 5% coverage (**Q1: Yes**), yet fails on operational compliance-limit events (**Q2: No**, **Q3: No** with `room_for_q3 = True`). Post-hoc diagnostics show that input/action distance (`support_only`) cuts `bad_rmse` FAR yet is **anti-correlated with `bad_event`** (`0.471` vs. `0.249` random on `ensemble_lstm` at 5%), and by 25% coverage every tested judge underperforms random ranking on `bad_event`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python scripts/run_smoke.py
python scripts/run_current_status_demo.py
python examples/custom_model_example.py --output results/custom_model_example
```

To run the optional `v3` BSM1 & PyTorch world-model stack:

```bash
pip install -e ".[dev,bsm1,learned]"
python scripts/v3_run.py --config configs/v3/stage_a.yaml --output results/v3/stage_a --workers 0
python scripts/v3_build_stage_b_figure.py
```

## Run the benchmark/demo

Fast public demos (no PyTorch or BSM1 extra required):

```bash
python scripts/run_current_status_demo.py
python scripts/run_smoke.py
python scripts/run_benchmark.py --model examples/custom_model_example.py:DampedLinearUserModel --output results/public_benchmark_run
```

Reproduce the frozen `v3` confirmatory BSM1 benchmark (requires `.[bsm1,learned]`):

```bash
python scripts/v3_run.py --config configs/v3/stage_b.yaml --output results/v3/stage_b --workers 0
```

## Plug in your own model

Implement a class matching `SimulatorModel`:

```python
model_id: str

def fit(self, train_batch) -> None:
    ...

def predict_rollout(self, initial_state, actions, disturbances, history=None):
    ...
```

Then evaluate locally:

```bash
python scripts/run_benchmark.py --model path/to/file.py:ClassName --output results/my_benchmark_run
```

See [`examples/custom_model_example.py`](examples/custom_model_example.py) and [`docs/custom_model_adapter.md`](docs/custom_model_adapter.md).

## Current evidence

### v3.0 Confirmatory Stage B (BSM1 — Frozen Protocol)

Provenance: `git_commit=692e15a` (`git_dirty=False`, tree-identical to `main` `194e3ee`), `protocol_sha256=3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9`. Eligible models on `judge_calibration_id`: `ensemble_lstm` (`0.1024`), `lstm_world` (`0.1574`) vs. `linear_narx` (`0.2308`) and `hold_last` (`0.8749`); `recurrent_world` (`0.3737`) and `mlp_state_space` (`1.9232`) did not pass eligibility.

| Question | Target | 5% Margin `[95% CI]` | 10% Margin `[95% CI]` | Verdict (`coverage_rule: both`) |
|---|---|---:|---:|:---:|
| **Q1** | `bad_rmse` (`bad_share=0.7626`) | `+0.7530` `[0.7277, 0.7740]` (`97.8%` rel) | `+0.7423` `[0.7280, 0.7554]` (`97.6%` rel) | **YES** |
| **Q2** | `bad_event` (`bad_share=0.2654`) | `+0.0628` `[-0.0319, +0.1375]` (`23.6%` rel) | `+0.0425` `[-0.0154, +0.1041]` (`15.7%` rel) | **NO** |
| **Q3** | `bad_event` guard (`room_for_q3=True`) | `-0.0020` vs. primary `[-0.1029, +0.1001]` | `-0.0220` vs. primary `[-0.0794, +0.0427]` | **NO** |

Primary v3 artifacts:

- Frozen protocol: [`docs/v3/protocol.md`](docs/v3/protocol.md)
- Confirmatory Stage B report & raw CSV: [`results/v3/stage_b/stage_b_report.md`](results/v3/stage_b/stage_b_report.md), [`results/v3/stage_b/stage_b_results.csv`](results/v3/stage_b/stage_b_results.csv)
- Stage B reading & post-hoc mechanism analysis: [`docs/v3/stage_b_reading.md`](docs/v3/stage_b_reading.md)
- Reproducible hero figure & manifest: [`docs/v3/figures/stage_b_hero.png`](docs/v3/figures/stage_b_hero.png), [`docs/v3/figures/stage_b_hero_manifest.json`](docs/v3/figures/stage_b_hero_manifest.json)
- Exploratory Stage A ODE report (does not answer Q1–Q3): [`results/v3/stage_a/stage_a_report.md`](results/v3/stage_a/stage_a_report.md)

### Earlier Benchmark Releases (`v1.1` / `v2`)

Historical `v1.1` and `v2` evidence remains preserved and reproducible (`docs/v2/figures/event_risk_vs_rmse_public.png`, `docs/v2/event_risk_failure_gallery.md`, `results/public_benchmark_run/`). Those earlier runs established a benchmark prototype, not a robust calibrated-refusal method claim: RMSE can look near-neutral while event-risk remains a failure mode — in short, calibrated refusal is target-dependent and not reliable for event-risk — motivating the powered, pre-registered `v3.0` BSM1 protocol above.

## What is not claimed

- This is not safety certification.
- This is not a product-ready digital twin.
- This is not a claim of general simulator reliability.
- This is not an autonomous control system.
- This is not evidence that calibrated refusal works generally.
- `v3` demonstrates a **negative** confirmatory outcome on `bad_event` (`Q2 = No`, `Q3 = No`), and at 25% coverage on BSM1 `bad_event` every tested judge underperforms random ranking.
- Only LSTM-family models (`lstm_world`, `ensemble_lstm`) passed BSM1 eligibility; `bad_event` 5% CI width (`0.1695`) exceeded the `0.10` precision target.

## Repository structure

- `src/scs/systems/`: dynamical systems (`two_tank`, `cstr`, `heat_exchanger`, and `bsm1` via `bsm2-python`).
- `src/scs/models/`: simulator interfaces, baselines, and PyTorch world-model adapters (`lstm_world`, `ensemble_lstm`, `recurrent_world`).
- `src/scs/validators/`: refusal/risk signals (`support`, `uncertainty`, `disagreement`, `invariants`, `repair`).
- `src/scs/metrics/`: trajectory, event, and selective risk metrics.
- `src/scs/experiments/`: `v3` pre-registered stage runner (`v3.py`), plus preserved `v1`/`v2` and release-check logic.
- `src/scs/reports/`: summary tables and reproducible `v3` Stage B figure builders (`v3_plots.py`).
- `configs/v3/`: frozen Stage B (`stage_b.yaml`) and exploratory Stage A (`stage_a.yaml`) configs.
- `docs/v3/`: frozen protocol, Stage B reading, plan, prior-work note, and hero figures.
- `results/v3/`: exploratory Stage A and confirmatory Stage B outputs.
- `examples/` & `scripts/`: custom-model adapters and CLI entry points.

## Reproducibility

Run the quickstart commands from a fresh checkout. To verify the release-readiness audit suite:

```bash
python scripts/check_public_release_ready.py --output results/public_release_audit
python scripts/check_fresh_clone_repro.py --repo-path . --output results/fresh_clone_check
python scripts/check_public_release_package.py --output results/public_release_package_check
```

## Citation

If you use this benchmark or the frozen BSM1 confirmatory results, please cite the metadata in [`CITATION.cff`](CITATION.cff).

## License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).

---

<details>
<summary><strong>Historical v1.1 Compatibility Status Blocks</strong> (retained for legacy evidence-sync tests)</summary>

## Compatibility Status Blocks

The sections below are retained so existing evidence-sync checks can verify the historical benchmark status. They are not stronger public claims.

<!-- SCS_CURRENT_STATUS_START -->
## Current Evidence Status

**Current allowed claim:** A weak but positive low-coverage result under the frozen protocol.

**Expansion status:** Expansion is currently blocked.

**Controlling gates:**
- Practical utility gate: `NARROW_TO_WEAK_LOW_COVERAGE_CLAIM`
- Repair signal role gate: `MARK_REPAIR_DIAGNOSTIC_ONLY_FOR_CSTR`

**What is supported:**
- TwoTank: calibrated low-coverage refusal has a practically meaningful positive effect.
- CSTR: calibrated low-coverage refusal has a positive but practically weak effect.
- `repair_amount` is correct as a bounds/projection signal but diagnostic-only for CSTR.
- `invariant_residual` is much more informative than repair on CSTR.

**What is not supported:**
- strong general selective simulation
- high-coverage reliability
- safety certification
- product readiness
- autonomous control
- plant-wide digital twin claims
- RSSM or third-system evidence
<!-- SCS_CURRENT_STATUS_END -->

<!-- SCS_USABILITY_START -->
## Run the Current Status Demo

```bash
python scripts/run_current_status_demo.py --config configs/status/benchmark_usability_v1_1.yaml --output results/demo
```

## What This Benchmark Tests

It tests refusal/ranking behavior for counterfactual simulator rollouts under intervention shift.

## What This Benchmark Does Not Test

It does not test simulator safety, plant-wide deployment, RSSM evidence, third-system evidence, autonomous control, or high-coverage reliability.

## Add Your Own Model

Implement the adapter described in `docs/custom_model_adapter.md`, inspect `examples/custom_model_example.py`, and run:

```bash
python examples/custom_model_example.py --output results/custom_model_example
```

## Local Model Comparison

```bash
python scripts/compare_models.py --config configs/experiments/calibrated_two_tank.yaml --models hold_last linear_narx mlp_state_space --output results/model_comparison
```

## Current Evidence Status

A weak but positive low-coverage refusal benchmark under a frozen protocol. TwoTank is stronger than CSTR. `repair_amount` is diagnostic-only for CSTR; `invariant_residual` is informative for CSTR.

## Claim Boundaries

This usability release does not change the scientific claim. It does not add RSSM, third-system evidence, product API, frontend, or deployment work.
<!-- SCS_USABILITY_END -->

</details>
