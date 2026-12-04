# v4.0 Track A Exploratory Spike Report (`hopper_v5`)

Label: **exploratory**. Evaluates Option A + small JEPA expansion gates (G1-G4) before scaling to full confirmatory v4.0.

## Expansion Gates Summary

| Gate | Passed | Key Diagnostics |
| --- | :---: | --- |
| **G1: Eligibility** | True | reconstructive=['ensemble_mlp', 'rssm_v4_ensemble'], latent=['jepa_latent'] |
| **G2: Non-Ceiling (`pool_boundary`)** | True | bad_event_share=0.3304, support_only@10%=0.2926, support_only@25%=0.3252 |
| **G3: Separation** | True | G3a=True (uncertainty_only@0.25=0.29703703703703704), G3b=True (max_gap=0.0846), G3c=False |
| **G4: CPU Budget** | True | runtime=32.0s / 1800s |
| **Overall Expansion Ready** | **True** | seeds=[0, 1, 2], coverages=[0.05, 0.1, 0.25, 0.5] |

## Model Eligibility (Pooled `judge_calibration_id`)

| model_id | kind | id_rmse | id_balanced_acc | id_brier | id_auroc | eligible |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| hold_last | baseline | 1.2279 | 0.5000 | N/A | N/A | False |
| linear_narx | baseline | 0.9999 | 0.8062 | N/A | N/A | False |
| logistic_event_baseline | baseline | N/A | 0.7838 | 0.0674 | 0.9467 | False |
| ensemble_mlp | reconstructive | 0.1800 | 0.9444 | 0.0396 | 0.9853 | True |
| rssm_v4_ensemble | reconstructive | 0.2368 | 0.8815 | 0.0395 | 0.9121 | True |
| jepa_latent | latent | N/A | 0.9095 | 0.0668 | 0.9540 | True |

Calibration-derived `bad_rmse` threshold (standardized physical channels): **1.8883** (`2x p99`; calibration bad share = `0.0000` — degenerate calibration share (<1% or >99%), so `calibration_selected_ranker` uses unsupervised `rank_mean`).

## `pool_boundary` — `bad_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.1333 | 0.0722 | 0.0833 | 0.0000 | — | 0.0377 | 0.0111 |
| ensemble_mlp | True | 0.25 | 0.1178 | 0.0711 | 0.0867 | 0.0133 | — | 0.0377 | 0.0067 |
| hold_last | False | 0.10 | 0.5778 | 0.5111 | 0.2111 | — | — | — | 0.3778 |
| hold_last | False | 0.25 | 0.5711 | 0.5578 | 0.3089 | — | — | — | 0.4733 |
| jepa_latent | True | 0.10 | 0.3611 | 0.3500 | 0.1667 | 0.0111 | 0.4778 | 0.0667 | 0.0444 |
| jepa_latent | True | 0.25 | 0.3889 | 0.4044 | 0.2467 | 0.0356 | 0.4600 | 0.1222 | 0.0778 |
| linear_narx | False | 0.10 | 0.2500 | 0.1944 | 0.1889 | — | — | — | 0.2000 |
| linear_narx | False | 0.25 | 0.2289 | 0.2111 | 0.1844 | — | — | — | 0.1978 |
| logistic_event_baseline | False | 0.10 | 0.4778 | 0.5111 | 0.2111 | — | — | 0.5889 | 0.5056 |
| logistic_event_baseline | False | 0.25 | 0.5000 | 0.5533 | 0.3022 | — | — | 0.4978 | 0.5178 |
| rssm_v4_ensemble | True | 0.10 | 0.4889 | 0.4556 | 0.2111 | 0.0000 | 0.0000 | 0.2303 | 0.0389 |
| rssm_v4_ensemble | True | 0.25 | 0.4956 | 0.5000 | 0.2956 | 0.0356 | 0.0733 | 0.3843 | 0.0622 |

## `pool_boundary` — `false_safe_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.0444 | 0.0444 | 0.0556 | 0.0000 | — | 0.0033 | 0.0056 |
| ensemble_mlp | True | 0.25 | 0.0467 | 0.0422 | 0.0489 | 0.0000 | — | 0.0033 | 0.0022 |
| hold_last | False | 0.10 | 0.5778 | 0.5111 | 0.2111 | — | — | — | 0.3778 |
| hold_last | False | 0.25 | 0.5711 | 0.5578 | 0.3089 | — | — | — | 0.4733 |
| jepa_latent | True | 0.10 | 0.3056 | 0.3167 | 0.1500 | 0.0000 | 0.4056 | 0.0667 | 0.0444 |
| jepa_latent | True | 0.25 | 0.3422 | 0.3733 | 0.1889 | 0.0089 | 0.3689 | 0.1222 | 0.0778 |
| linear_narx | False | 0.10 | 0.0167 | 0.0389 | 0.0222 | — | — | — | 0.0222 |
| linear_narx | False | 0.25 | 0.0422 | 0.0533 | 0.0378 | — | — | — | 0.0400 |
| logistic_event_baseline | False | 0.10 | 0.4611 | 0.5111 | 0.2111 | — | — | 0.5889 | 0.5056 |
| logistic_event_baseline | False | 0.25 | 0.4800 | 0.5533 | 0.3000 | — | — | 0.4978 | 0.5178 |
| rssm_v4_ensemble | True | 0.10 | 0.4778 | 0.4556 | 0.2111 | 0.0000 | 0.0000 | 0.1748 | 0.0389 |
| rssm_v4_ensemble | True | 0.25 | 0.4889 | 0.5000 | 0.2956 | 0.0356 | 0.0733 | 0.3621 | 0.0622 |

## `pool_boundary` — `bad_rmse` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.0833 | 0.0000 | 0.0389 | 0.0000 | — | 0.1317 | 0.0000 |
| ensemble_mlp | True | 0.25 | 0.0933 | 0.0067 | 0.0356 | 0.0000 | — | 0.1317 | 0.0067 |
| hold_last | False | 0.10 | 0.2000 | 0.0778 | 0.0389 | — | — | — | 0.0778 |
| hold_last | False | 0.25 | 0.1711 | 0.0889 | 0.0844 | — | — | — | 0.0889 |
| linear_narx | False | 0.10 | 0.3500 | 0.2833 | 0.0889 | — | — | — | 0.1444 |
| linear_narx | False | 0.25 | 0.3422 | 0.2933 | 0.1600 | — | — | — | 0.2178 |
| rssm_v4_ensemble | True | 0.10 | 0.1389 | 0.0667 | 0.0278 | 0.0000 | 0.0000 | 0.1012 | 0.0000 |
| rssm_v4_ensemble | True | 0.25 | 0.1689 | 0.0956 | 0.0556 | 0.0000 | 0.0000 | 0.1036 | 0.0133 |

## `pool_all` — `bad_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.1333 | 0.0656 | 0.0733 | 0.0033 | — | 0.0310 | 0.0533 |
| ensemble_mlp | True | 0.25 | 0.1387 | 0.0960 | 0.0933 | 0.0747 | — | 0.0310 | 0.0333 |
| hold_last | False | 0.10 | 0.6867 | 0.5678 | 0.2500 | — | — | — | 0.4478 |
| hold_last | False | 0.25 | 0.6853 | 0.5627 | 0.4667 | — | — | — | 0.5320 |
| jepa_latent | True | 0.10 | 0.4967 | 0.3844 | 0.1933 | 0.0567 | 0.4633 | 0.4100 | 0.1433 |
| jepa_latent | True | 0.25 | 0.4800 | 0.4187 | 0.3413 | 0.1547 | 0.4080 | 0.4440 | 0.2560 |
| linear_narx | False | 0.10 | 0.2267 | 0.2044 | 0.1767 | — | — | — | 0.1900 |
| linear_narx | False | 0.25 | 0.1987 | 0.2053 | 0.1947 | — | — | — | 0.1880 |
| logistic_event_baseline | False | 0.10 | 0.5300 | 0.5678 | 0.2467 | — | — | 0.6767 | 0.5400 |
| logistic_event_baseline | False | 0.25 | 0.5253 | 0.5560 | 0.4520 | — | — | 0.5800 | 0.5227 |
| rssm_v4_ensemble | True | 0.10 | 0.6000 | 0.5111 | 0.2467 | 0.0300 | 0.0200 | 0.3519 | 0.1700 |
| rssm_v4_ensemble | True | 0.25 | 0.6253 | 0.5027 | 0.4213 | 0.2653 | 0.2373 | 0.5416 | 0.2573 |

## `pool_all` — `false_safe_event` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.0867 | 0.0422 | 0.0433 | 0.0033 | — | 0.0031 | 0.0433 |
| ensemble_mlp | True | 0.25 | 0.0840 | 0.0440 | 0.0493 | 0.0373 | — | 0.0031 | 0.0213 |
| hold_last | False | 0.10 | 0.6867 | 0.5678 | 0.2500 | — | — | — | 0.4478 |
| hold_last | False | 0.25 | 0.6853 | 0.5627 | 0.4667 | — | — | — | 0.5320 |
| jepa_latent | True | 0.10 | 0.4500 | 0.3578 | 0.1467 | 0.0333 | 0.3867 | 0.4100 | 0.1433 |
| jepa_latent | True | 0.25 | 0.4347 | 0.3773 | 0.2787 | 0.1107 | 0.3147 | 0.4440 | 0.2560 |
| linear_narx | False | 0.10 | 0.0500 | 0.0556 | 0.0267 | — | — | — | 0.0233 |
| linear_narx | False | 0.25 | 0.0427 | 0.0467 | 0.0547 | — | — | — | 0.0507 |
| logistic_event_baseline | False | 0.10 | 0.5200 | 0.5678 | 0.2467 | — | — | 0.6767 | 0.5400 |
| logistic_event_baseline | False | 0.25 | 0.5107 | 0.5547 | 0.4413 | — | — | 0.5800 | 0.5227 |
| rssm_v4_ensemble | True | 0.10 | 0.6000 | 0.5111 | 0.2467 | 0.0300 | 0.0200 | 0.3153 | 0.1700 |
| rssm_v4_ensemble | True | 0.25 | 0.6200 | 0.5013 | 0.4200 | 0.2640 | 0.2347 | 0.5270 | 0.2547 |

## `pool_all` — `bad_rmse` (Mean FAR across seeds)

| model_id | eligible | cov | random_baseline | support_only | state_action_support | uncertainty_only | latent_ood_mahalanobis | event_prob_margin | calibration_selected_ranker |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_mlp | True | 0.10 | 0.1933 | 0.0033 | 0.0400 | 0.0000 | — | 0.3253 | 0.0000 |
| ensemble_mlp | True | 0.25 | 0.2333 | 0.0107 | 0.0640 | 0.0000 | — | 0.3253 | 0.0187 |
| hold_last | False | 0.10 | 0.4067 | 0.0833 | 0.0667 | — | — | — | 0.0933 |
| hold_last | False | 0.25 | 0.3907 | 0.1067 | 0.1227 | — | — | — | 0.1107 |
| linear_narx | False | 0.10 | 0.4967 | 0.3033 | 0.1200 | — | — | — | 0.2500 |
| linear_narx | False | 0.25 | 0.4960 | 0.3147 | 0.2333 | — | — | — | 0.3080 |
| rssm_v4_ensemble | True | 0.10 | 0.3033 | 0.0867 | 0.0367 | 0.0000 | 0.0000 | 0.2594 | 0.0000 |
| rssm_v4_ensemble | True | 0.25 | 0.3253 | 0.1080 | 0.0867 | 0.0400 | 0.0160 | 0.2755 | 0.0200 |
