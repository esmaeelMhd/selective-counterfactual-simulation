# v3 Stage B report

Label: confirmatory. This report lists the numbers the decision rules use. The reading of Q1, Q2, and Q3 is written by hand.

The margin is the random false-accept rate minus the judge false-accept rate. A positive margin means the judge accepts fewer bad scenarios than that random ranking. This is not the v2 `absolute_margin`, which selects the lowest test-set false-accept rate among simple and stronger baselines.

## Provenance

- git_commit: `692e15ae6f9f5c664439519cb959485372a16335`
- git_dirty: `False`
- protocol_sha256: `3c0005b254f6fd2c536246e57a9056971bac2f337aa29c1cf8817c036ef0f1e9`
- rmse_metric: bsm1 standardized_state

## Eligibility

Working rule for this run: mean RMSE on `judge_calibration_id` is strictly below `hold_last` and `linear_narx` on that system. Eligibility does not read judge-test rows. Learned models passing: 1 system(s) (bsm1).

| system_id | model_id | id_rmse | baseline_hold_last_id_rmse | baseline_linear_narx_id_rmse | eligible |
| --- | --- | --- | --- | --- | --- |
| bsm1 | ensemble_lstm | 0.1024 | 0.8749 | 0.2308 | True |
| bsm1 | hold_last | 0.8749 | 0.8749 | 0.2308 | False |
| bsm1 | linear_narx | 0.2308 | 0.8749 | 0.2308 | False |
| bsm1 | lstm_world | 0.1574 | 0.8749 | 0.2308 | True |
| bsm1 | mlp_state_space | 1.9232 | 0.8749 | 0.2308 | False |
| bsm1 | recurrent_world | 0.3737 | 0.8749 | 0.2308 | False |

## Primary coverages (Q1 and Q2)

Bootstrap of the seed-level mean margin of eligible models, for `calibration_selected_candidate_ranker` only, separately at every primary coverage. `mean_relative_margin` is the ratio of means (`mean_margin / mean_random_far`), matching Q3. One seed cannot make an interval. The width limit at 5% is 0.10. A row is degenerate when under 1% or over 99% of scenarios are bad. Its margin is fixed by the labels, so it does not count toward the check. `thin_models` counts the eligible models whose own bad share is under or over the same limits. Their margins are fixed by the labels and pull the average toward zero. Degenerate 5% rows: 0. All informative 5% rows narrower than the limit, with one on every system: False.

| system_id | badness_target | coverage | n_seeds | bad_share | degenerate | n_models | thin_models | mean_margin | mean_relative_margin | bootstrap_low | bootstrap_high | interval_width | narrower_than_limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bsm1 | bad_event | 0.0500 | 10 | 0.2654 | False | 2 | 0 | 0.0628 | 0.2355 | -0.0319 | 0.1375 | 0.1695 | False |
| bsm1 | bad_event | 0.1000 | 10 | 0.2654 | False | 2 | 0 | 0.0425 | 0.1565 | -0.0154 | 0.1041 | 0.1194 | False |
| bsm1 | bad_rmse | 0.0500 | 10 | 0.7626 | False | 2 | 0 | 0.7530 | 0.9779 | 0.7277 | 0.7740 | 0.0463 | True |
| bsm1 | bad_rmse | 0.1000 | 10 | 0.7626 | False | 2 | 0 | 0.7423 | 0.9760 | 0.7280 | 0.7554 | 0.0274 | True |

## Settings used

Frozen confirmatory settings from the stage config.

- horizon: 480
- ensemble members: 5
- training settings: check_every 5, early_stopping True, lstm_epochs 120, mlp_max_iter 80, patience 3, rssm_epochs 120, validation_fraction 0.15, validation_gap 18
- `bad_rmse` threshold per system: bsm1 0.4691
- `rmse_metric` per system: bsm1 standardized_state
- seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
- minimum judge-test scenarios: 2000

## Descriptive coverages

Descriptive only. These coverages are not part of any decision rule, and nothing was selected or tuned on them. They show how the judges compare where fewer in-distribution scenarios are left to accept. Each column averages over eligible models for which that judge is defined (for example, `uncertainty_only` and `event_guard_no_invariant` cover models with native epistemic uncertainty only).

| system_id | badness_target | coverage | random | primary | best_simple_on_calibration | support_only | uncertainty_only | disagreement_only | event_guard_no_invariant | bad_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bsm1 | bad_event | 0.2500 | 0.2669 | 0.2780 | 0.2945 | 0.3408 | 0.2806 | 0.2802 | 0.2876 | 0.2654 |
| bsm1 | bad_event | 0.5000 | 0.2667 | 0.2706 | 0.2771 | 0.2548 | 0.2877 | 0.2817 | 0.2766 | 0.2654 |
| bsm1 | bad_event | 0.7500 | 0.2662 | 0.2588 | 0.2542 | 0.2610 | 0.2577 | 0.2509 | 0.2638 | 0.2654 |
| bsm1 | bad_rmse | 0.2500 | 0.7610 | 0.0861 | 0.0926 | 0.1817 | 0.0422 | 0.0865 | 0.0373 | 0.7626 |
| bsm1 | bad_rmse | 0.5000 | 0.7638 | 0.5252 | 0.5252 | 0.5252 | 0.4851 | 0.5252 | 0.4854 | 0.7626 |
| bsm1 | bad_rmse | 0.7500 | 0.7632 | 0.6834 | 0.6834 | 0.6834 | 0.6567 | 0.6834 | 0.6568 | 0.7626 |

## Event guard at primary coverages (Q3)

Confirmatory Q3 numbers across all primary coverages. `event_guard` is the v2 candidate: the maximum calibration-percentile rank of invariant, disagreement, and support. `event_guard_no_invariant` replaces invariant with uncertainty, so it needs no full-state signal. `margin_vs_primary` and `margin_vs_calibration_simple` use the simple baseline chosen on calibration rows. Only eligible models enter the averages. A guard is not computed when one of its inputs is missing.

| guard | system_id | badness_target | coverage | n_models | event_guard_far | primary_far | calibration_simple_far | margin_vs_primary | rel_vs_primary | ci_low_vs_primary | ci_high_vs_primary | margin_vs_calibration_simple | rel_vs_simple | ci_low_vs_simple | ci_high_vs_simple | room_for_q3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| event_guard_no_invariant | bsm1 | bad_event | 0.0500 | 1 | 0.1900 | 0.1880 | 0.1860 | -0.0020 | -0.0105 | -0.1029 | 0.1001 | -0.0040 | -0.0214 | -0.1064 | 0.1051 | True |
| event_guard_no_invariant | bsm1 | bad_event | 0.1000 | 1 | 0.2355 | 0.2135 | 0.2400 | -0.0220 | -0.1029 | -0.0794 | 0.0427 | 0.0045 | 0.0189 | -0.0655 | 0.0840 | True |
| event_guard_no_invariant | bsm1 | bad_rmse | 0.0500 | 1 | 0.0185 | 0.0240 | 0.0620 | 0.0055 | 0.2280 | -0.0146 | 0.0321 | 0.0435 | 0.7012 | 0.0227 | 0.0639 | False |
| event_guard_no_invariant | bsm1 | bad_rmse | 0.1000 | 1 | 0.0230 | 0.0260 | 0.0500 | 0.0030 | 0.1137 | -0.0117 | 0.0204 | 0.0270 | 0.5391 | 0.0121 | 0.0422 | False |

`room_for_q3` is true only when both the primary ranker and the calibration-chosen simple baseline have a false-accept rate of at least 0.05. The yes rule asks for an absolute improvement of 0.05 over both, and a false-accept rate cannot fall below zero, so where this is false Q3 cannot be yes whatever the guard does.
