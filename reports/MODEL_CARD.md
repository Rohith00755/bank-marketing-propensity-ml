# Model Card: Bank Term-Deposit Propensity Classifier

## Intended Use & Problem Formulation
- **Task**: Predict pre-call probability that a retail banking client subscribes to a term deposit (`y = yes`).
- **Leakage Guard**: Raw column `duration` (last contact duration in seconds) is explicitly dropped before splitting and modeling because call duration is only observable *after* the call completes.
- **Selected Champion**: `hist_gradient_boosting` (selected on 5-fold CV PR-AUC `0.4574`, decision threshold `0.1930` tuned on validation split for F1).

## Dataset Provenance & Audit
- **Source**: [UCI Bank Marketing (`bank-full.csv`)](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip)
- **CSV SHA-256**: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`
- **Raw Rows / Columns**: `45,211` rows x `17` columns
- **Exact Duplicates Removed (post-leakage-drop)**: `16`
- **Modeling Rows / Features**: `45,195` rows x `15` raw input features
- **Positive Class Rate**: `11.70%` (`5,289` positives)
- **Stratified Splits**: Train `31,635` | Validation `6,780` | Test `6,780` (seed `42`)

## Held-Out Test Benchmark

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Brier Score | Top-Decile Lift | Size (MB) | Batch ms / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_prior` | 0.5000 ± 0.0000 | 0.1170 ± 0.0001 | 0.5000 | 0.1170 | 0.0000 | 0.1033 | 0.83x | 0.003 | 150.60 |
| `logistic_regression` | 0.7706 ± 0.0056 | 0.4144 ± 0.0103 | 0.7626 | 0.3792 | 0.4263 | 0.0876 | 4.01x | 0.003 | 84.86 |
| `random_forest` | 0.8013 ± 0.0061 | 0.4550 ± 0.0119 | 0.8024 | 0.4301 | 0.4862 | 0.0830 | 4.20x | 5.397 | 155.34 |
| `hist_gradient_boosting` **(Champion)** | 0.8017 ± 0.0028 | 0.4574 ± 0.0129 | 0.8037 | 0.4398 | 0.4836 | 0.0825 | 4.27x | 0.184 | 27.85 |

## Champion 95% Bootstrap Confidence Intervals (1,000 Test Resamples)
- **ROC-AUC**: `0.8037` (95% CI: `[0.7853, 0.8209]`)
- **PR-AUC**: `0.4398` (95% CI: `[0.4027, 0.4760]`)
- **F1 Score**: `0.4836` (95% CI: `[0.4536, 0.5133]`)
- **Brier Score**: `0.0825` (95% CI: `[0.0777, 0.0876]`)
- **Top-Decile Lift**: `4.27x` (95% CI: `[3.99x, 4.58x]`)

## Top Permutation Feature Importances (PR-AUC Drop on Test Split)

| Rank | Feature | Mean PR-AUC Drop | Std |
| ---: | --- | ---: | ---: |
| 1 | `poutcome` | 0.12530 | 0.00554 |
| 2 | `month` | 0.11436 | 0.00598 |
| 3 | `contact` | 0.07202 | 0.00545 |
| 4 | `day` | 0.05902 | 0.00533 |
| 5 | `pdays` | 0.02779 | 0.00264 |
| 6 | `housing` | 0.01452 | 0.00438 |
| 7 | `age` | 0.01155 | 0.00205 |
| 8 | `balance` | 0.00878 | 0.00258 |
| 9 | `campaign` | 0.00756 | 0.00242 |
| 10 | `previous` | 0.00517 | 0.00213 |

## Limitations, External Validity & Production Readiness
- **Historical Dataset Scope (Not Production-Ready As-Is)**: Campaign data originates from a single Portuguese retail bank during 2008–2010; temporal, macroeconomic, and customer-mix shift means the model must be validated, re-calibrated, and monitored on newer external target-domain data before production deployment.
- **Slice Disparities**: Subpopulations with `poutcome=success` or `contact=unknown` exhibit markedly different base conversion rates (`positive_rate`), documented in `reports/metrics.json` and `reports/figures/slice_error_analysis.png`.
