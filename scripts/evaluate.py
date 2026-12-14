"""Verify saved model artifact against the deterministic held-out test split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bank_propensity.config import ARTIFACTS_DIR, DATA_RAW_DIR, RAW_CSV_FILENAME, REPORTS_DIR, TrainingConfig
from bank_propensity.data import (
    download_bank_marketing,
    load_raw_dataframe,
    split_dataset,
    validate_and_prepare_dataset,
)
from bank_propensity.evaluation import compute_metrics_at_threshold
from bank_propensity.predict import PropensityPredictor


def main() -> None:
    predictor = PropensityPredictor()
    metrics_path = REPORTS_DIR / "metrics.json"
    saved_report = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else None
    )

    if not (DATA_RAW_DIR / RAW_CSV_FILENAME).exists():
        download_bank_marketing()

    raw_df = load_raw_dataframe()
    prepared_df, _ = validate_and_prepare_dataset(raw_df, TrainingConfig())
    splits = split_dataset(prepared_df, TrainingConfig())

    probs = predictor.pipeline.predict_proba(splits.X_test)[:, 1]
    recomputed = compute_metrics_at_threshold(
        splits.y_test, probs, threshold=predictor.threshold
    ).to_dict()

    output = {
        "artifact_model": str(ARTIFACTS_DIR / "model.joblib"),
        "champion_model": predictor.metadata["champion_model"],
        "recomputed_test_metrics": recomputed,
    }
    if saved_report:
        champ = saved_report["champion_model"]
        output["saved_test_metrics"] = saved_report["models"][champ]["test_metrics"]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
