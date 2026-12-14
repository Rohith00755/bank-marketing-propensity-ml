"""Reproducible model training, cross-validation, selection, and artifact export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from bank_propensity.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    OUTPUTS_DIR,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    REPORTS_DIR,
    TrainingConfig,
)
from bank_propensity.data import (
    DatasetSplits,
    download_bank_marketing,
    load_raw_dataframe,
    split_dataset,
    validate_and_prepare_dataset,
)
from bank_propensity.evaluation import (
    benchmark_operational_profile,
    bootstrap_confidence_intervals,
    compute_metrics_at_threshold,
    compute_raw_permutation_importance,
    compute_slice_analysis,
    find_optimal_f1_threshold,
    generate_evaluation_figures,
)
from bank_propensity.features import build_preprocessor


def build_candidate_models(seed: int) -> dict[str, tuple[Pipeline, str]]:
    """Return candidate model pipelines paired with short architectural rationale."""
    specs: list[tuple[str, Any, bool, str]] = [
        (
            "dummy_prior",
            DummyClassifier(strategy="prior", random_state=seed),
            True,
            "Naive stratified prior-rate baseline predicting training base rate.",
        ),
        (
            "logistic_regression",
            LogisticRegression(C=0.5, max_iter=1500, random_state=seed),
            True,
            "L2-regularized linear baseline on standardized + one-hot features.",
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=5,
                max_features="sqrt",
                n_jobs=-1,
                random_state=seed,
            ),
            False,
            "Depth- and leaf-regularized bagged decision tree ensemble.",
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                max_iter=350,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=seed,
            ),
            False,
            "L2-regularized histogram gradient boosted trees with early stopping.",
        ),
    ]

    catalog: dict[str, tuple[Pipeline, str]] = {}
    for name, estimator, scale_numeric, rationale in specs:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
                ("classifier", estimator),
            ]
        )
        catalog[name] = (pipe, rationale)
    return catalog


def _compute_reference_profile(X_train: pd.DataFrame) -> dict[str, int | float | str]:
    """Extract training-split median/mode baseline values for local attribution."""
    profile: dict[str, int | float | str] = {}
    for col in RAW_NUMERIC_FEATURES:
        profile[col] = float(X_train[col].median())
    for col in RAW_CATEGORICAL_FEATURES:
        profile[col] = str(X_train[col].mode().iloc[0])
    return profile


def _evaluate_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    config: TrainingConfig,
) -> dict[str, float]:
    """Run stratified k-fold CV on the training split only."""
    cv = StratifiedKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=config.random_seed
    )
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        n_jobs=1,
    )
    return {
        "roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
        "pr_auc_mean": round(float(np.mean(scores["test_pr_auc"])), 4),
        "pr_auc_std": round(float(np.std(scores["test_pr_auc"])), 4),
    }


def _export_sample_predictions(
    champion_pipeline: Pipeline,
    splits: DatasetSplits,
    threshold: float,
    outputs_dir: Path,
    n_samples: int = 24,
) -> dict[str, str]:
    """Export held-out test set sample predictions stratified across risk tiers."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    probs = champion_pipeline.predict_proba(splits.X_test)[:, 1]
    eval_df = splits.X_test.copy()
    eval_df["y_true"] = splits.y_test
    eval_df["prob_subscribe"] = np.round(probs, 5)
    eval_df["predicted_subscribe"] = (probs >= threshold).astype(int)
    eval_df["correct"] = (eval_df["y_true"] == eval_df["predicted_subscribe"]).astype(
        bool
    )
    eval_df["propensity_tier"] = np.where(
        probs >= 0.50,
        "High",
        np.where(probs >= threshold, "Medium", "Low"),
    )

    per_tier = max(1, n_samples // 3)
    parts: list[pd.DataFrame] = []
    for tier in ("High", "Medium", "Low"):
        subset = eval_df[eval_df["propensity_tier"] == tier]
        if len(subset) > 0:
            take = min(per_tier, len(subset))
            parts.append(subset.sample(n=take, random_state=42))

    sampled = pd.concat(parts, axis=0) if parts else eval_df.head(n_samples)
    sampled = sampled.sort_values("prob_subscribe", ascending=False).reset_index(
        drop=True
    )

    csv_path = outputs_dir / "sample_predictions.csv"
    json_path = outputs_dir / "sample_predictions.json"
    sampled.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(sampled.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    return {"csv": str(csv_path), "json": str(json_path)}


def _build_model_card_markdown(report: dict[str, Any]) -> str:
    """Render a clean markdown Model Card summarizing verified benchmark results."""
    champ = report["champion_model"]
    champ_test = report["models"][champ]["test_metrics"]
    champ_ci = report["champion_bootstrap_ci95"]
    audit = report["dataset_audit"]
    splits_meta = report["splits"]

    lines = [
        "# Model Card: Bank Term-Deposit Propensity Classifier",
        "",
        "## Intended Use & Problem Formulation",
        "- **Task**: Predict pre-call probability that a retail banking client subscribes to a term deposit (`y = yes`).",
        "- **Leakage Guard**: Raw column `duration` (last contact duration in seconds) is explicitly dropped before splitting and modeling because call duration is only observable *after* the call completes.",
        f"- **Selected Champion**: `{champ}` (selected on 5-fold CV PR-AUC `{report['models'][champ]['cv_metrics']['pr_auc_mean']:.4f}`, decision threshold `{champ_test['threshold']:.4f}` tuned on validation split for F1).",
        "",
        "## Dataset Provenance & Audit",
        f"- **Source**: [UCI Bank Marketing (`bank-full.csv`)]({report['dataset_manifest']['source_url']})",
        f"- **CSV SHA-256**: `{report['dataset_manifest']['csv_sha256']}`",
        f"- **Raw Rows / Columns**: `{audit['raw_rows']:,}` rows x `{audit['raw_columns']}` columns",
        f"- **Exact Duplicates Removed (post-leakage-drop)**: `{audit['post_leakage_exact_duplicate_rows']:,}`",
        f"- **Modeling Rows / Features**: `{audit['modeling_rows']:,}` rows x `{audit['modeling_features']}` raw input features",
        f"- **Positive Class Rate**: `{audit['positive_rate'] * 100:.2f}%` (`{audit['positive_count']:,}` positives)",
        f"- **Stratified Splits**: Train `{splits_meta['train_rows']:,}` | Validation `{splits_meta['val_rows']:,}` | Test `{splits_meta['test_rows']:,}` (seed `{report['config']['random_seed']}`)",
        "",
        "## Held-Out Test Benchmark",
        "",
        "| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Brier Score | Top-Decile Lift | Size (MB) | Batch ms / 1k |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name, info in report["models"].items():
        cv = info["cv_metrics"]
        tm = info["test_metrics"]
        op = info["operational_profile"]
        tag = " **(Champion)**" if name == champ else ""
        lines.append(
            f"| `{name}`{tag} | {cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f} | "
            f"{cv['pr_auc_mean']:.4f} ± {cv['pr_auc_std']:.4f} | "
            f"{tm['roc_auc']:.4f} | {tm['pr_auc']:.4f} | {tm['f1']:.4f} | "
            f"{tm['brier_score']:.4f} | {tm['top_decile_lift']:.2f}x | "
            f"{op['model_size_mb']:.3f} | {op['batch_latency_ms_per_1k']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Champion 95% Bootstrap Confidence Intervals (1,000 Test Resamples)",
            f"- **ROC-AUC**: `{champ_test['roc_auc']:.4f}` (95% CI: `[{champ_ci['roc_auc']['ci95_low']:.4f}, {champ_ci['roc_auc']['ci95_high']:.4f}]`)",
            f"- **PR-AUC**: `{champ_test['pr_auc']:.4f}` (95% CI: `[{champ_ci['pr_auc']['ci95_low']:.4f}, {champ_ci['pr_auc']['ci95_high']:.4f}]`)",
            f"- **F1 Score**: `{champ_test['f1']:.4f}` (95% CI: `[{champ_ci['f1']['ci95_low']:.4f}, {champ_ci['f1']['ci95_high']:.4f}]`)",
            f"- **Brier Score**: `{champ_test['brier_score']:.4f}` (95% CI: `[{champ_ci['brier_score']['ci95_low']:.4f}, {champ_ci['brier_score']['ci95_high']:.4f}]`)",
            f"- **Top-Decile Lift**: `{champ_test['top_decile_lift']:.2f}x` (95% CI: `[{champ_ci['top_decile_lift']['ci95_low']:.2f}x, {champ_ci['top_decile_lift']['ci95_high']:.2f}x]`)",
            "",
            "## Top Permutation Feature Importances (PR-AUC Drop on Test Split)",
            "",
            "| Rank | Feature | Mean PR-AUC Drop | Std |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    for idx, item in enumerate(report["permutation_importance"][:10], start=1):
        lines.append(
            f"| {idx} | `{item['feature']}` | {item['pr_auc_drop_mean']:.5f} | {item['pr_auc_drop_std']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## Limitations, External Validity & Production Readiness",
            "- **Historical Dataset Scope (Not Production-Ready As-Is)**: Campaign data originates from a single Portuguese retail bank during 2008–2010; temporal, macroeconomic, and customer-mix shift means the model must be validated, re-calibrated, and monitored on newer external target-domain data before production deployment.",
            "- **Slice Disparities**: Subpopulations with `poutcome=success` or `contact=unknown` exhibit markedly different base conversion rates (`positive_rate`), documented in `reports/metrics.json` and `reports/figures/slice_error_analysis.png`.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_training_pipeline(
    config: TrainingConfig = TrainingConfig(),
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Execute end-to-end reproducible dataset fetch, CV, training, evaluation, and export."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    manifest = download_bank_marketing()
    raw_df = load_raw_dataframe()
    prepared_df, audit = validate_and_prepare_dataset(raw_df, config=config)
    splits = split_dataset(prepared_df, config=config)

    catalog = build_candidate_models(seed=config.random_seed)
    model_results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    for name, (pipeline, rationale) in catalog.items():
        cv_metrics = _evaluate_cv(pipeline, splits.X_train, splits.y_train, config)

        t0 = time.perf_counter()
        pipeline.fit(splits.X_train, splits.y_train)
        train_time_s = time.perf_counter() - t0

        train_probs = pipeline.predict_proba(splits.X_train)[:, 1]
        val_probs = pipeline.predict_proba(splits.X_val)[:, 1]
        test_probs = pipeline.predict_proba(splits.X_test)[:, 1]

        opt_threshold = (
            0.5
            if name == "dummy_prior"
            else find_optimal_f1_threshold(splits.y_val, val_probs)
        )

        train_metrics = compute_metrics_at_threshold(
            splits.y_train,
            train_probs,
            threshold=opt_threshold,
            benefit_tp=config.benefit_true_positive,
            cost_fp=config.cost_false_positive,
        )
        val_metrics = compute_metrics_at_threshold(
            splits.y_val,
            val_probs,
            threshold=opt_threshold,
            benefit_tp=config.benefit_true_positive,
            cost_fp=config.cost_false_positive,
        )
        test_metrics = compute_metrics_at_threshold(
            splits.y_test,
            test_probs,
            threshold=opt_threshold,
            benefit_tp=config.benefit_true_positive,
            cost_fp=config.cost_false_positive,
        )

        tmp_path = artifacts_dir / f"_tmp_{name}.joblib"
        op_profile = benchmark_operational_profile(pipeline, splits.X_test, tmp_path)
        op_profile["train_time_s"] = round(float(train_time_s), 3)
        if tmp_path.exists():
            tmp_path.unlink()

        model_results[name] = {
            "rationale": rationale,
            "cv_metrics": cv_metrics,
            "train_metrics": train_metrics.to_dict(),
            "val_metrics": val_metrics.to_dict(),
            "test_metrics": test_metrics.to_dict(),
            "generalization_gap_roc_auc": round(
                train_metrics.roc_auc - val_metrics.roc_auc, 4
            ),
            "generalization_gap_pr_auc": round(
                train_metrics.pr_auc - val_metrics.pr_auc, 4
            ),
            "operational_profile": op_profile,
        }
        fitted_pipelines[name] = pipeline
        test_probs_by_model[name] = test_probs

    non_dummy = [m for m in model_results if m != "dummy_prior"]
    champion_name = max(
        non_dummy, key=lambda m: model_results[m]["cv_metrics"]["pr_auc_mean"]
    )
    champion_pipeline = fitted_pipelines[champion_name]
    champion_threshold = float(model_results[champion_name]["val_metrics"]["threshold"])
    champion_test_probs = test_probs_by_model[champion_name]

    bootstrap_ci = bootstrap_confidence_intervals(
        splits.y_test,
        champion_test_probs,
        threshold=champion_threshold,
        n_iterations=config.bootstrap_iterations,
        seed=config.random_seed,
    )
    slice_rows = compute_slice_analysis(
        splits.X_test, splits.y_test, champion_test_probs, threshold=champion_threshold
    )
    perm_importance = compute_raw_permutation_importance(
        champion_pipeline, splits.X_test, splits.y_test, seed=config.random_seed
    )

    figure_paths = generate_evaluation_figures(
        figures_dir=figures_dir,
        model_results=model_results,
        y_test=splits.y_test,
        test_probs=test_probs_by_model,
        champion_name=champion_name,
        champion_threshold=champion_threshold,
        perm_importance=perm_importance,
        slice_rows=slice_rows,
    )

    model_path = artifacts_dir / "model.joblib"
    joblib.dump(champion_pipeline, model_path, compress=3)

    metadata = {
        "champion_model": champion_name,
        "decision_threshold": champion_threshold,
        "model_size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 4),
        "raw_features": list(RAW_NUMERIC_FEATURES) + list(RAW_CATEGORICAL_FEATURES),
        "reference_profile": _compute_reference_profile(splits.X_train),
        "dataset_sha256": manifest["csv_sha256"],
        "random_seed": config.random_seed,
    }
    (artifacts_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    sample_paths = _export_sample_predictions(
        champion_pipeline, splits, champion_threshold, outputs_dir=outputs_dir
    )

    report = {
        "config": {
            "random_seed": config.random_seed,
            "test_size": config.test_size,
            "val_size": config.val_size,
            "cv_folds": config.cv_folds,
            "bootstrap_iterations": config.bootstrap_iterations,
            "drop_leaky_duration": config.drop_leaky_duration,
            "deduplicate_exact_rows": config.deduplicate_exact_rows,
        },
        "dataset_manifest": manifest,
        "dataset_audit": audit.to_dict(),
        "splits": {
            "train_rows": int(len(splits.X_train)),
            "train_positive_rate": round(float(np.mean(splits.y_train)), 4),
            "val_rows": int(len(splits.X_val)),
            "val_positive_rate": round(float(np.mean(splits.y_val)), 4),
            "test_rows": int(len(splits.X_test)),
            "test_positive_rate": round(float(np.mean(splits.y_test)), 4),
        },
        "champion_model": champion_name,
        "models": model_results,
        "champion_bootstrap_ci95": bootstrap_ci,
        "permutation_importance": perm_importance,
        "slice_analysis": slice_rows,
        "generated_figures": figure_paths,
        "sample_predictions": sample_paths,
    }

    (reports_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (reports_dir / "MODEL_CARD.md").write_text(
        _build_model_card_markdown(report), encoding="utf-8"
    )

    return report
