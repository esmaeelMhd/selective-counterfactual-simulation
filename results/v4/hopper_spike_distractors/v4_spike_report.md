# v4.0 Track A Exploratory Spike Report (`hopper_v5_d10`)

Label: **exploratory**. Evaluates Option A + small JEPA expansion gates (G1-G4) before scaling to full confirmatory v4.0.

## Expansion Gates Summary

| Gate | Passed | Key Diagnostics |
| --- | :---: | --- |
| **G1: Eligibility** | True | reconstructive=['ensemble_mlp', 'rssm_v4_ensemble'], latent=['jepa_latent'] |
| **G2: Non-Ceiling (`pool_boundary`)** | True | bad_event_share=0.3649, support_only@10%=0.3593, support_only@25%=0.3793 |
| **G3: Separation** | True | G3a=True (uncertainty_only@0.1=0.3240740740740741), G3b=True (max_gap=0.5833), G3c=True |
| **G4: CPU Budget** | True | runtime=37.0s / 1800s |
| **Overall Expansion Ready** | **True** | seeds=[0, 1, 2], coverages=[0.05, 0.1, 0.25, 0.5] |

## Model Eligibility (Pooled `judge_calibration_id`)

| model_id | kind | id_rmse | id_balanced_acc | id_brier | id_auroc | eligible |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| hold_last | baseline | 1.2279 | 0.5000 | N/A | N/A | False |
| linear_narx | baseline | 1.0003 | 0.7952 | N/A | N/A | False |
| logistic_event_baseline | baseline | N/A | 0.7909 | 0.0735 | 0.9387 | False |
| ensemble_mlp | reconstructive | 0.3021 | 0.8425 | 0.0705 | 0.9441 | True |
| rssm_v4_ensemble | reconstructive | 0.3382 | 0.7481 | 0.0738 | 0.8437 | True |
| jepa_latent | latent | N/A | 0.8985 | 0.0714 | 0.9544 | True |

Calibration-derived `bad_rmse` threshold (standardized physical channels): **2.4383** (`2x p99`; calibration bad share = `0.0000` — degenerate calibration share (<1% or >99%), so `calibration_selected_ranker` uses unsupervised `rank_mean`).

## `pool_boundary` — `bad_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.1556 | 0.1389 | 0.1167 | 0.0056 | — | 0.0455 | 0.0000 |
| ensemble_mlp | True | 0.25 | 0.1400 | 0.1300 | 0.1156 | 0.0111 | — | 0.0455 | 0.0089 |
| hold_last | False | 0.10 | 0.5778 | 0.5111 | 0.2278 | — | — | — | 0.4222 |
| hold_last | False | 0.25 | 0.5711 | 0.5578 | 0.3622 | — | — | — | 0.5000 |
| jepa_latent | True | 0.10 | 0.4056 | 0.4278 | 0.1444 | 0.0000 | 0.6111 | 0.2333 | 0.5833 |
| jepa_latent | True | 0.25 | 0.4311 | 0.4622 | 0.2511 | 0.0978 | 0.5644 | 0.2778 | 0.4778 |
| linear_narx | False | 0.10 | 0.2611 | 0.2111 | 0.2111 | — | — | — | 0.2074 |
| linear_narx | False | 0.25 | 0.2333 | 0.2111 | 0.2044 | — | — | — | 0.2233 |
| logistic_event_baseline | False | 0.10 | 0.4889 | 0.5111 | 0.2222 | — | — | 0.5611 | 0.4611 |
| logistic_event_baseline | False | 0.25 | 0.5067 | 0.5533 | 0.3489 | — | — | 0.5022 | 0.5089 |
| rssm_v4_ensemble | True | 0.10 | 0.5222 | 0.5111 | 0.2167 | 0.1000 | 0.1111 | 0.3506 | 0.5722 |
| rssm_v4_ensemble | True | 0.25 | 0.5400 | 0.5456 | 0.3356 | 0.2289 | 0.3022 | 0.4614 | 0.5956 |

## `pool_boundary` — `false_safe_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.0778 | 0.1000 | 0.0889 | 0.0000 | — | 0.0038 | 0.0000 |
| ensemble_mlp | True | 0.25 | 0.0867 | 0.1033 | 0.0800 | 0.0000 | — | 0.0038 | 0.0022 |
| hold_last | False | 0.10 | 0.5778 | 0.5111 | 0.2278 | — | — | — | 0.4222 |
| hold_last | False | 0.25 | 0.5711 | 0.5578 | 0.3622 | — | — | — | 0.5000 |
| jepa_latent | True | 0.10 | 0.3556 | 0.4167 | 0.1167 | 0.0000 | 0.5333 | 0.2333 | 0.5833 |
| jepa_latent | True | 0.25 | 0.3911 | 0.4489 | 0.2156 | 0.0911 | 0.5022 | 0.2778 | 0.4756 |
| linear_narx | False | 0.10 | 0.0222 | 0.0444 | 0.0333 | — | — | — | 0.0222 |
| linear_narx | False | 0.25 | 0.0422 | 0.0511 | 0.0467 | — | — | — | 0.0467 |
| logistic_event_baseline | False | 0.10 | 0.4667 | 0.5111 | 0.2222 | — | — | 0.5611 | 0.4611 |
| logistic_event_baseline | False | 0.25 | 0.4844 | 0.5533 | 0.3422 | — | — | 0.5022 | 0.5089 |
| rssm_v4_ensemble | True | 0.10 | 0.5000 | 0.5111 | 0.2167 | 0.1000 | 0.0944 | 0.2783 | 0.5556 |
| rssm_v4_ensemble | True | 0.25 | 0.5222 | 0.5389 | 0.3333 | 0.2156 | 0.2822 | 0.4325 | 0.5889 |

## `pool_boundary` — `bad_rmse` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.0167 | 0.0000 | 0.0167 | 0.0000 | — | 0.0213 | 0.0000 |
| ensemble_mlp | True | 0.25 | 0.0089 | 0.0000 | 0.0111 | 0.0000 | — | 0.0213 | 0.0000 |
| hold_last | False | 0.10 | 0.0556 | 0.0167 | 0.0000 | — | — | — | 0.0167 |
| hold_last | False | 0.25 | 0.0511 | 0.0233 | 0.0178 | — | — | — | 0.0233 |
| linear_narx | False | 0.10 | 0.2611 | 0.2139 | 0.0722 | — | — | — | 0.1000 |
| linear_narx | False | 0.25 | 0.2533 | 0.2233 | 0.1356 | — | — | — | 0.1622 |
| rssm_v4_ensemble | True | 0.10 | 0.0944 | 0.0278 | 0.0000 | 0.0000 | 0.0000 | 0.0768 | 0.0000 |
| rssm_v4_ensemble | True | 0.25 | 0.0889 | 0.0367 | 0.0133 | 0.0200 | 0.0267 | 0.0688 | 0.0156 |

## `pool_all` — `bad_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.1467 | 0.1411 | 0.1200 | 0.0033 | — | 0.0318 | 0.0033 |
| ensemble_mlp | True | 0.25 | 0.1747 | 0.1293 | 0.1093 | 0.1213 | — | 0.0318 | 0.0613 |
| hold_last | False | 0.10 | 0.6867 | 0.5678 | 0.2933 | — | — | — | 0.4778 |
| hold_last | False | 0.25 | 0.6853 | 0.5627 | 0.4827 | — | — | — | 0.5400 |
| jepa_latent | True | 0.10 | 0.5167 | 0.4744 | 0.1967 | 0.0233 | 0.5567 | 0.5367 | 0.6267 |
| jepa_latent | True | 0.25 | 0.5293 | 0.4600 | 0.3427 | 0.2733 | 0.4947 | 0.5320 | 0.5133 |
| linear_narx | False | 0.10 | 0.2233 | 0.2144 | 0.1967 | — | — | — | 0.2233 |
| linear_narx | False | 0.25 | 0.1987 | 0.2027 | 0.2120 | — | — | — | 0.2053 |
| logistic_event_baseline | False | 0.10 | 0.5233 | 0.5678 | 0.2833 | — | — | 0.6667 | 0.5333 |
| logistic_event_baseline | False | 0.25 | 0.5213 | 0.5587 | 0.4653 | — | — | 0.5693 | 0.5160 |
| rssm_v4_ensemble | True | 0.10 | 0.5900 | 0.5578 | 0.2667 | 0.1700 | 0.2167 | 0.3445 | 0.6267 |
| rssm_v4_ensemble | True | 0.25 | 0.6160 | 0.5413 | 0.4547 | 0.4040 | 0.4320 | 0.5127 | 0.6160 |

## `pool_all` — `false_safe_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.1033 | 0.1078 | 0.0833 | 0.0000 | — | 0.0045 | 0.0033 |
| ensemble_mlp | True | 0.25 | 0.1267 | 0.0933 | 0.0787 | 0.0773 | — | 0.0045 | 0.0293 |
| hold_last | False | 0.10 | 0.6867 | 0.5678 | 0.2933 | — | — | — | 0.4778 |
| hold_last | False | 0.25 | 0.6853 | 0.5627 | 0.4827 | — | — | — | 0.5400 |
| jepa_latent | True | 0.10 | 0.4833 | 0.4678 | 0.1733 | 0.0233 | 0.4867 | 0.5367 | 0.6267 |
| jepa_latent | True | 0.25 | 0.4893 | 0.4267 | 0.2987 | 0.2547 | 0.4480 | 0.5320 | 0.5120 |
| linear_narx | False | 0.10 | 0.0500 | 0.0522 | 0.0367 | — | — | — | 0.0333 |
| linear_narx | False | 0.25 | 0.0440 | 0.0427 | 0.0640 | — | — | — | 0.0587 |
| logistic_event_baseline | False | 0.10 | 0.5100 | 0.5678 | 0.2833 | — | — | 0.6667 | 0.5333 |
| logistic_event_baseline | False | 0.25 | 0.5027 | 0.5560 | 0.4560 | — | — | 0.5693 | 0.5160 |
| rssm_v4_ensemble | True | 0.10 | 0.5800 | 0.5578 | 0.2667 | 0.1667 | 0.2000 | 0.2652 | 0.6167 |
| rssm_v4_ensemble | True | 0.25 | 0.6000 | 0.5360 | 0.4493 | 0.3867 | 0.4133 | 0.4727 | 0.6120 |

## `pool_all` — `bad_rmse` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.1100 | 0.0000 | 0.0133 | 0.0000 | — | 0.2287 | 0.0000 |
| ensemble_mlp | True | 0.25 | 0.1387 | 0.0027 | 0.0107 | 0.0000 | — | 0.2287 | 0.0013 |
| hold_last | False | 0.10 | 0.2467 | 0.0200 | 0.0100 | — | — | — | 0.0367 |
| hold_last | False | 0.25 | 0.2280 | 0.0307 | 0.0267 | — | — | — | 0.0400 |
| linear_narx | False | 0.10 | 0.4067 | 0.2400 | 0.1033 | — | — | — | 0.1333 |
| linear_narx | False | 0.25 | 0.4027 | 0.2400 | 0.1760 | — | — | — | 0.1973 |
| rssm_v4_ensemble | True | 0.10 | 0.2133 | 0.0333 | 0.0100 | 0.0000 | 0.0167 | 0.2308 | 0.0100 |
| rssm_v4_ensemble | True | 0.25 | 0.2200 | 0.0493 | 0.0307 | 0.0453 | 0.0347 | 0.2210 | 0.0373 |
