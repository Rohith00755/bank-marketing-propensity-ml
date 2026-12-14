"""Evaluation metrics, bootstrap CIs, threshold selection, slice analysis, and plotting."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ClassificationMetrics:
    """Comprehensive binary classification and business-value metrics."""

    roc_auc: float
    pr_auc: float
    brier_score: float
    log_loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    threshold: float
    top_decile_lift: float
    expected_net_value_per_1k: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_top_decile_lift(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute positive-class lift in the top 10% highest-propensity predictions."""
    base_rate = float(np.mean(y_true))
    if base_rate == 0.0:
        return 0.0
    k = max(1, int(np.ceil(0.10 * len(y_true))))
    top_idx = np.argsort(y_prob)[::-1][:k]
    top_rate = float(np.mean(y_true[top_idx]))
    return top_rate / base_rate


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    benefit_tp: float = 8.0,
    cost_fp: float = 1.0,
) -> ClassificationMetrics:
    """Compute probabilistic and thresholded metrics for a binary classifier."""
    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    net_value = (tp * benefit_tp - fp * cost_fp) / max(1, len(y_true)) * 1000.0

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob))

    return ClassificationMetrics(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        brier_score=float(brier_score_loss(y_true, y_prob_clipped)),
        log_loss=float(log_loss(y_true, y_prob_clipped, labels=[0, 1])),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        threshold=float(threshold),
        top_decile_lift=float(compute_top_decile_lift(y_true, y_prob)),
        expected_net_value_per_1k=float(net_value),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select decision threshold on validation probabilities maximizing F1."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (
        2.0
        * precisions[:-1]
        * recalls[:-1]
        / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_iterations: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute 95% percentile bootstrap confidence intervals on key test metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    records: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "f1": [],
        "brier_score": [],
        "top_decile_lift": [],
    }

    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        y_pred = (yp >= threshold).astype(int)
        records["roc_auc"].append(float(roc_auc_score(yt, yp)))
        records["pr_auc"].append(float(average_precision_score(yt, yp)))
        records["f1"].append(float(f1_score(yt, y_pred, zero_division=0)))
        records["brier_score"].append(float(brier_score_loss(yt, np.clip(yp, 1e-7, 1 - 1e-7))))
        records["top_decile_lift"].append(float(compute_top_decile_lift(yt, yp)))

    summary: dict[str, dict[str, float]] = {}
    for metric_name, values in records.items():
        arr = np.asarray(values, dtype=float)
        summary[metric_name] = {
            "mean": float(np.mean(arr)),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }
    return summary


def benchmark_operational_profile(
    pipeline: Any,
    X_sample: pd.DataFrame,
    tmp_model_path: Path,
) -> dict[str, float]:
    """Measure serialized artifact size and batch/single-row inference latency."""
    joblib.dump(pipeline, tmp_model_path, compress=3)
    size_mb = tmp_model_path.stat().st_size / (1024.0 * 1024.0)

    batch_df = X_sample.iloc[: min(1000, len(X_sample))].copy()
    single_df = X_sample.iloc[[0]].copy()

    # Warmup call so lazy caches do not skew timing
    _ = pipeline.predict_proba(single_df)

    batch_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = pipeline.predict_proba(batch_df)
        batch_times.append((time.perf_counter() - t0) * 1000.0)
    batch_ms_per_1k = float(np.median(batch_times)) * (1000.0 / len(batch_df))

    single_times: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        _ = pipeline.predict_proba(single_df)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model_size_mb": round(float(size_mb), 4),
        "batch_latency_ms_per_1k": round(batch_ms_per_1k, 3),
        "single_row_latency_ms": round(float(np.median(single_times)), 3),
    }


def compute_slice_analysis(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    min_slice_size: int = 100,
) -> list[dict[str, Any]]:
    """Evaluate champion model performance across key customer and campaign slices."""
    df_eval = X_test.copy()
    df_eval["age_group"] = pd.cut(
        df_eval["age"],
        bins=[0, 29, 45, 60, 120],
        labels=["<30", "30-45", "46-60", ">60"],
    ).astype(str)

    slice_columns = ("age_group", "contact", "poutcome", "housing", "education")
    rows: list[dict[str, Any]] = []

    for col in slice_columns:
        for val in sorted(df_eval[col].astype(str).unique()):
            mask = (df_eval[col].astype(str) == val).to_numpy()
            count = int(mask.sum())
            if count < min_slice_size:
                continue
            yt = y_test[mask]
            yp = y_prob[mask]
            y_pred = (yp >= threshold).astype(int)
            roc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else None
            pr = float(average_precision_score(yt, yp)) if yt.sum() > 0 else 0.0
            rows.append(
                {
                    "slice_feature": col,
                    "slice_value": val,
                    "count": count,
                    "positive_rate": round(float(np.mean(yt)), 4),
                    "roc_auc": round(roc, 4) if roc is not None else None,
                    "pr_auc": round(pr, 4),
                    "f1": round(float(f1_score(yt, y_pred, zero_division=0)), 4),
                    "precision": round(
                        float(precision_score(yt, y_pred, zero_division=0)), 4
                    ),
                    "recall": round(
                        float(recall_score(yt, y_pred, zero_division=0)), 4
                    ),
                }
            )
    return rows


def compute_raw_permutation_importance(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    seed: int = 42,
    n_repeats: int = 8,
) -> list[dict[str, float | str]]:
    """Measure PR-AUC drop when permuting each raw input column on test data."""
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    items = []
    for col, mean_imp, std_imp in zip(
        X_test.columns, result.importances_mean, result.importances_std
    ):
        items.append(
            {
                "feature": str(col),
                "pr_auc_drop_mean": round(float(mean_imp), 5),
                "pr_auc_drop_std": round(float(std_imp), 5),
            }
        )
    items.sort(key=lambda d: float(d["pr_auc_drop_mean"]), reverse=True)
    return items


def generate_evaluation_figures(
    figures_dir: Path,
    model_results: dict[str, dict[str, Any]],
    y_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    champion_name: str,
    champion_threshold: float,
    perm_importance: list[dict[str, float | str]],
    slice_rows: list[dict[str, Any]],
) -> list[str]:
    """Render reproducible PNG charts summarizing benchmark and diagnostic analysis."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created_paths: list[str] = []

    # 1. Model comparison bar chart (ROC-AUC, PR-AUC, F1)
    names = list(model_results.keys())
    roc_vals = [model_results[m]["test_metrics"]["roc_auc"] for m in names]
    pr_vals = [model_results[m]["test_metrics"]["pr_auc"] for m in names]
    f1_vals = [model_results[m]["test_metrics"]["f1"] for m in names]

    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    ax.bar(x - width, roc_vals, width, label="ROC-AUC", color="#1f77b4")
    ax.bar(x, pr_vals, width, label="PR-AUC", color="#2ca02c")
    ax.bar(x + width, f1_vals, width, label="F1 (Val-Tuned)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Test Score")
    ax.set_title("Model Benchmark Comparison on Held-Out Test Split")
    ax.legend(frameon=True)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    p1 = figures_dir / "model_comparison.png"
    fig.savefig(p1)
    plt.close(fig)
    created_paths.append(str(p1))

    # 2. ROC & Precision-Recall curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=160)
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = model_results[name]["test_metrics"]["roc_auc"]
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_val:.3f})")

        if name == "dummy_prior":
            continue
        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = model_results[name]["test_metrics"]["pr_auc"]
        axes[1].plot(rec, prec, lw=2, label=f"{name} (AP={pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves (Test Split)")
    axes[0].legend(fontsize=8, loc="lower right")

    base_rate = float(np.mean(y_test))
    axes[1].axhline(base_rate, color="k", linestyle="--", lw=1, alpha=0.6, label=f"Base rate ({base_rate:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves (Test Split)")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    p2 = figures_dir / "roc_and_pr_curves.png"
    fig.savefig(p2)
    plt.close(fig)
    created_paths.append(str(p2))

    # 3. Calibration curve + Confusion Matrix for Champion
    champ_probs = test_probs[champion_name]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    for name, probs in test_probs.items():
        if name == "dummy_prior":
            continue
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
        brier = model_results[name]["test_metrics"]["brier_score"]
        axes[0].plot(mean_pred, frac_pos, marker="o", lw=1.8, label=f"{name} (Brier={brier:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Subscription Rate")
    axes[0].set_title("Probability Calibration (10 Quantile Bins)")
    axes[0].legend(fontsize=8)

    champ_pred = (champ_probs >= champion_threshold).astype(int)
    cm = confusion_matrix(y_test, champ_pred, labels=[0, 1])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: No", "Pred: Yes"],
        yticklabels=["Actual: No", "Actual: Yes"],
        ax=axes[1],
    )
    axes[1].set_title(f"{champion_name} Confusion Matrix (t={champion_threshold:.3f})")
    fig.tight_layout()
    p3 = figures_dir / "calibration_and_confusion_matrix.png"
    fig.savefig(p3)
    plt.close(fig)
    created_paths.append(str(p3))

    # 4. Permutation Feature Importance
    top_imp = perm_importance[:12][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160)
    feats = [item["feature"] for item in top_imp]
    means = [float(item["pr_auc_drop_mean"]) for item in top_imp]
    stds = [float(item["pr_auc_drop_std"]) for item in top_imp]
    ax.barh(feats, means, xerr=stds, color="#2a7b88", alpha=0.9, capsize=3)
    ax.set_xlabel("Mean PR-AUC Drop on Permutation (Test Set)")
    ax.set_title(f"Top Feature Importance ({champion_name})")
    fig.tight_layout()
    p4 = figures_dir / "permutation_importance.png"
    fig.savefig(p4)
    plt.close(fig)
    created_paths.append(str(p4))

    # 5. Slice-based Error Analysis (PR-AUC & F1 across key slices)
    slice_df = pd.DataFrame(slice_rows)
    if not slice_df.empty:
        slice_df["label"] = slice_df["slice_feature"] + "=" + slice_df["slice_value"]
        slice_df = slice_df.sort_values("pr_auc", ascending=True)
        fig, ax = plt.subplots(figsize=(10, max(5.0, 0.32 * len(slice_df))), dpi=160)
        y_pos = np.arange(len(slice_df))
        ax.barh(y_pos - 0.18, slice_df["pr_auc"], 0.36, label="PR-AUC", color="#2ca02c")
        ax.barh(y_pos + 0.18, slice_df["f1"], 0.36, label="F1", color="#ff7f0e")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(
            [f"{lbl} (n={cnt})" for lbl, cnt in zip(slice_df["label"], slice_df["count"])],
            fontsize=8,
        )
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Score")
        ax.set_title(f"Slice-Based Evaluation Across Subpopulations ({champion_name})")
        ax.legend()
        fig.tight_layout()
        p5 = figures_dir / "slice_error_analysis.png"
        fig.savefig(p5)
        plt.close(fig)
        created_paths.append(str(p5))

    return created_paths
