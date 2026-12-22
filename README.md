# Bank Term-Deposit Propensity ML

Reproducible end-to-end tabular machine learning repository for predicting pre-call client subscription propensity on the public **UCI Bank Marketing** dataset (`bank-full.csv`, `45,211` records), complete with cryptographic dataset verification, target-leakage guards, 5-fold stratified cross-validation, 95% bootstrap confidence intervals, slice-based error analysis, exported sample predictions, unit/integration tests, and both CLI and FastAPI web demos.

---

![Bank marketing workflow. Pre-call features to Model selection to Held-out test](docs/workflow.svg)

## What does 4.27× lift mean?

Rank the held-out clients by predicted subscription probability. The highest-scoring tenth had **4.27 times** the overall test subscription rate. This measures how well the ranking concentrates subscribers.

**Verification** — The [benchmark](#3-reproducible-benchmark-results) reports **0.4398 PR-AUC** for histogram gradient boosting. Compare the [individual predictions](#5-sample-held-out-predictions) with their actual labels to see where the model makes mistakes.

## 1. Problem Statement & Leakage Guard

Retail outbound campaigns face an imbalanced conversion landscape (`11.70%` positive subscription rate across `45,195` deduplicated records). Reaching out indiscriminately wastes advisor bandwidth and causes customer fatigue.

A critical pitfall in the raw UCI Bank Marketing dataset is the `duration` attribute (last call duration in seconds). As noted in the official UCI dataset documentation, call duration is unknown prior to placing a call and strongly leaks the outcome (`duration = 0` almost always implies `y = no`). **This pipeline enforces a strict pre-call formulation by dropping `duration` before deduplication, splitting, or featurization**, verified by automated tests.

---

## 2. Public Dataset & Audit

- **Source**: [UCI Machine Learning Repository — Bank Marketing (`bank-full.csv`)](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip)
- **Verified CSV SHA-256**: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`
- **Raw Dimensions**: `45,211` rows × `17` columns (`0` explicit `NaN` nulls; missingness encoded as `"unknown"` in `job` [288], `education` [1,857], `contact` [13,020], `poutcome` [36,959], and sentinel `pdays == -1` [36,954])
- **Post-Leakage Deduplication**: Removing `duration` exposes `16` exact feature+target duplicate rows, which are deduplicated prior to splitting to prevent train/validation/test overlap (`45,195` modeling rows, `15` raw pre-call features, `5,289` positives = `11.70%`)
- **Stratified Splits (`seed=42`)**: Train `31,635` (70%) | Validation `6,780` (15%) | Test `6,780` (15%)

---

## 3. Reproducible Benchmark Results

All preprocessing (`StandardScaler`, `OrdinalEncoder` for `education`, `OneHotEncoder` for nominal features, plus stateless domain features in `BankFeatureEngineer`) is encapsulated inside a scikit-learn `Pipeline` fitted strictly on the training fold/split. Models are selected via **5-fold Stratified CV PR-AUC**, operating thresholds are tuned strictly on the **validation split** (maximizing F1), and final metrics are evaluated once on the **held-out test split**.

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Brier Score | Top-Decile Lift | Artifact Size (MB) | Batch Latency (ms / 1k) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_prior` | 0.5000 ± 0.0000 | 0.1170 ± 0.0001 | 0.5000 | 0.1170 | 0.0000 | 0.1033 | 0.83x | 0.003 | 150.60 |
| `logistic_regression` | 0.7706 ± 0.0056 | 0.4144 ± 0.0103 | 0.7626 | 0.3792 | 0.4263 | 0.0876 | 4.01x | 0.003 | 84.86 |
| `random_forest` | 0.8013 ± 0.0061 | 0.4550 ± 0.0119 | 0.8024 | 0.4301 | 0.4862 | 0.0830 | 4.20x | 5.397 | 155.34 |
| **`hist_gradient_boosting` (Champion)** | **0.8017 ± 0.0028** | **0.4574 ± 0.0129** | **0.8037** | **0.4398** | **0.4836** | **0.0825** | **4.27x** | **0.184** | **27.85** |

### Champion 95% Bootstrap Confidence Intervals (1,000 Test Resamples)

- **ROC-AUC**: `0.8037` (95% CI: `[0.7853, 0.8209]`)
- **PR-AUC**: `0.4398` (95% CI: `[0.4027, 0.4760]`)
- **F1 Score** (at validation-tuned threshold `0.1930`): `0.4836` (95% CI: `[0.4536, 0.5133]`) — `Precision = 0.4505`, `Recall = 0.5221` (`TP=414, FP=505, FN=379, TN=5482`)
- **Brier Score**: `0.0825` (95% CI: `[0.0777, 0.0876]`)
- **Top-Decile Lift**: `4.27x` (95% CI: `[3.99x, 4.58x]`)

Why `hist_gradient_boosting` is selected over `random_forest`:
- Higher 5-fold CV PR-AUC (`0.4574` vs `0.4550`) with tighter ROC-AUC variance across folds (`±0.0028` vs `±0.0061`).
- Lower train-to-validation overfitting gap in PR-AUC (`0.1139` vs `0.1941`).
- Superior held-out ranking and calibration (`0.4398` PR-AUC, `0.0825` Brier, `4.27x` lift@10%).
- **29× smaller serialized pipeline** (`0.184 MB` vs `5.397 MB`) and **5.6× faster batch scoring** (`27.85 ms` vs `155.34 ms` per 1,000 rows).

---

## 4. Visual Evidence & Slice Diagnostics

| Benchmark & Curves | Calibration & Confusion Matrix |
| --- | --- |
| ![Model Comparison](reports/figures/model_comparison.png) | ![Calibration and Confusion Matrix](reports/figures/calibration_and_confusion_matrix.png) |
| ![ROC and PR Curves](reports/figures/roc_and_pr_curves.png) | ![Permutation Importance](reports/figures/permutation_importance.png) |

### Key Drivers & Subpopulation Findings
- **Top Permutation Importance Signals (Test PR-AUC Drop)**: `poutcome` (`0.12530`), `month` (`0.11436`), `contact` (`0.07202`), `day` (`0.05902`), `pdays` (`0.02779`), and `housing` (`0.01452`).
- **Slice-Based Error Analysis** ([full slice metrics](reports/metrics.json), [slice chart](reports/figures/slice_error_analysis.png)):
  - Prior campaign subscribers (`poutcome=success`, `n=221`) convert at `61.54%` (`PR-AUC=0.7204`, `F1=0.7619`).
  - Clients with unknown contact channel (`contact=unknown`, `n=1,970`) convert at only `3.76%` (`PR-AUC=0.1289`, `F1=0.1609`), driving low recall (`0.0946`) at the global threshold.
  - Clients without a housing loan (`housing=no`, `n=3,104`) convert at `15.95%` (`PR-AUC=0.4980`) vs `8.11%` (`PR-AUC=0.3076`) for mortgage holders (`housing=yes`, `n=3,676`).

---

## 5. Sample Held-Out Predictions

Full stratified sample predictions (24 real test-set rows across High / Medium / Low propensity tiers) are saved in [`outputs/sample_predictions.csv`](outputs/sample_predictions.csv) and [`outputs/sample_predictions.json`](outputs/sample_predictions.json). Excerpt:

| age | job | balance | housing | contact | month | poutcome | y_true | prob_subscribe | predicted | tier |
| ---: | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| 21 | student | 123 | no | telephone | nov | success | 1 | 0.76738 | 1 | High |
| 27 | blue-collar | 644 | no | cellular | jun | success | 1 | 0.68658 | 1 | High |
| 32 | management | 8929 | no | cellular | mar | unknown | 1 | 0.53346 | 1 | High |
| 52 | self-employed | 4012 | no | cellular | aug | other | 1 | 0.39450 | 1 | Medium |
| 64 | retired | 1176 | no | cellular | feb | unknown | 0 | 0.23774 | 1 | Medium |
| 48 | blue-collar | 1794 | yes | cellular | may | failure | 0 | 0.03673 | 0 | Low |
| 42 | admin. | 818 | yes | unknown | may | unknown | 0 | 0.02771 | 0 | Low |

---

## 6. Quickstart

### Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e . --no-deps
```

### Reproduce Dataset Fetch, Training, & Verification

> **Zero-Setup Inference vs. Full Reproduction:** Both `artifacts/model.joblib` (`188 KB`) and `artifacts/model_metadata.json` are tracked in the repository so `scripts/demo.py` and `scripts/predict.py` run immediately from a fresh clone. Raw data (`data/raw/bank-full.csv`) is intentionally excluded from git and is reproducibly fetched and SHA-256 verified by `scripts/download_data.py` (auto-fetched by `scripts/train.py` and `scripts/evaluate.py`). Every push to `main` also runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on a fresh Ubuntu runner to verify out-of-the-box inference, `pytest`, and end-to-end training.

```powershell
# 1. Download UCI dataset and verify SHA-256 checksum
.\.venv\Scripts\python.exe scripts\download_data.py

# 2. Train all models, run 5-fold CV + 1,000-resample bootstrap CIs, export artifacts & charts
.\.venv\Scripts\python.exe scripts\train.py

# 3. Recompute held-out test metrics from saved artifacts/model.joblib
.\.venv\Scripts\python.exe scripts\evaluate.py

# 4. Run unit and integration test suite
.\.venv\Scripts\pytest.exe
```

### Run CLI & Web Demos

```powershell
# Interactive terminal demo with persona scoring, local drivers, and test-set samples
.\.venv\Scripts\python.exe scripts\demo.py --mode cli

# FastAPI inference API + Interactive Browser Demo UI at http://127.0.0.1:8000
.\.venv\Scripts\python.exe scripts\demo.py --mode web --port 8000

# Single-record JSON inference
.\.venv\Scripts\python.exe scripts\predict.py --json '{"age":62,"job":"retired","marital":"married","education":"tertiary","default":"no","balance":4850,"housing":"no","loan":"no","contact":"cellular","day":14,"month":"oct","campaign":1,"pdays":92,"previous":2,"poutcome":"success"}'
```

---

## 7. Scope, Limitations & Production Readiness

- **Historical Benchmark Only**: This model is trained on the public 2008–2010 UCI Portuguese retail bank campaign dataset (`bank-full.csv`). It has **not** been validated on contemporary or external bank populations and must undergo prospective evaluation, probability re-calibration, and drift monitoring before any production deployment.
- **Pre-Call Assumptions**: Inference assumes all 15 pre-call schema attributes are available at scoring time and follows the same category vocabulary (`unknown` permitted for `job`, `education`, `contact`, `poutcome`).

---

## 8. Repository Structure

```text
bank-marketing-propensity-ml/
├── .github/workflows/
│   └── ci.yml                       # Fresh-runner CI: out-of-the-box demo, pytest, full train
├── artifacts/
│   ├── model.joblib                 # Trained champion pipeline (~188 KB) for zero-setup inference
│   └── model_metadata.json
├── outputs/
│   ├── sample_predictions.csv       # Real held-out test predictions across tiers
│   └── sample_predictions.json
├── reports/
│   ├── MODEL_CARD.md                # Model card with benchmark & limitations
│   ├── metrics.json                 # Complete CV, val, test, CI, and slice metrics
│   └── figures/                     # Generated matplotlib/seaborn diagnostics
├── scripts/
│   ├── download_data.py             # Reproducible UCI download + SHA-256 audit
│   ├── train.py                     # End-to-end training & benchmark pipeline
│   ├── evaluate.py                  # Artifact verification against held-out test split
│   ├── predict.py                   # Batch CSV / JSON CLI scoring
│   └── demo.py                      # CLI and FastAPI web demo launcher
├── src/bank_propensity/
│   ├── api.py                       # FastAPI service (/api/predict, /api/model-info)
│   ├── config.py                    # Schema, category contracts, seed, checksums
│   ├── data.py                      # Download, audit, leakage guard, stratified splits
│   ├── evaluation.py                # Metrics, bootstrap CIs, slices, plots
│   ├── features.py                  # Stateless domain features + ColumnTransformer
│   ├── modeling.py                  # Candidate training, CV, artifact & card export
│   ├── predict.py                   # Predictor + counterfactual local driver explanations
│   └── static/index.html            # Self-contained interactive web UI
├── tests/
│   ├── test_data_and_features.py
│   └── test_pipeline_and_api.py
├── pyproject.toml
├── requirements.txt
└── LICENSE
```
