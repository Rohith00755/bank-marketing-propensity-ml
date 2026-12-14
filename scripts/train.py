"""Reproducible CLI entrypoint for dataset download, training, evaluation, and export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bank_propensity.config import (
    BOOTSTRAP_ITERATIONS,
    CV_FOLDS,
    RANDOM_SEED,
    TrainingConfig,
)
from bank_propensity.modeling import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Bank Marketing propensity models reproducibly."
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS, help="Stratified CV folds.")
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=BOOTSTRAP_ITERATIONS,
        help="Bootstrap resamples for test 95% confidence intervals.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        random_seed=args.seed,
        cv_folds=args.cv_folds,
        bootstrap_iterations=args.bootstrap_iterations,
    )
    report = run_training_pipeline(config=config)

    champ = report["champion_model"]
    print(f"\nChampion model: {champ}")
    print(
        "Dataset rows: "
        f"raw={report['dataset_audit']['raw_rows']:,}, "
        f"modeling={report['dataset_audit']['modeling_rows']:,} "
        f"(positives={report['dataset_audit']['positive_rate'] * 100:.2f}%)"
    )
    print("\nTest Benchmark Summary:")
    header = (
        f"{'Model':<24} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>8} "
        f"{'Brier':>8} {'Lift@10%':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, info in report["models"].items():
        tm = info["test_metrics"]
        mark = "*" if name == champ else " "
        print(
            f"{mark}{name:<23} {tm['roc_auc']:>8.4f} {tm['pr_auc']:>8.4f} "
            f"{tm['f1']:>8.4f} {tm['brier_score']:>8.4f} {tm['top_decile_lift']:>8.2f}x"
        )
    print("\nSaved reports/metrics.json, reports/MODEL_CARD.md, reports/figures/*.png, outputs/sample_predictions.*")


if __name__ == "__main__":
    main()
