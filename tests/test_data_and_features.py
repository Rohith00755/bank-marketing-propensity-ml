"""Unit tests for schema validation, leakage prevention, splitting, and featurization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bank_propensity.config import TARGET_COLUMN, TrainingConfig
from bank_propensity.data import split_dataset, validate_and_prepare_dataset
from bank_propensity.features import BankFeatureEngineer, build_preprocessor


def _make_sample_raw_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    jobs = ["management", "technician", "retired", "blue-collar", "unknown"]
    edu = ["primary", "secondary", "tertiary", "unknown"]
    months = ["jan", "mar", "may", "aug", "oct"]
    poutcomes = ["unknown", "failure", "success"]
    contacts = ["cellular", "telephone", "unknown"]

    df = pd.DataFrame(
        {
            "age": rng.integers(22, 72, size=n),
            "job": rng.choice(jobs, size=n),
            "marital": rng.choice(["single", "married", "divorced"], size=n),
            "education": rng.choice(edu, size=n),
            "default": rng.choice(["no", "yes"], size=n, p=[0.95, 0.05]),
            "balance": rng.integers(-500, 12000, size=n),
            "housing": rng.choice(["no", "yes"], size=n),
            "loan": rng.choice(["no", "yes"], size=n, p=[0.8, 0.2]),
            "contact": rng.choice(contacts, size=n),
            "day": rng.integers(1, 29, size=n),
            "month": rng.choice(months, size=n),
            "duration": rng.integers(30, 900, size=n),
            "campaign": rng.integers(1, 7, size=n),
            "pdays": rng.choice([-1, 45, 120, 210], size=n, p=[0.7, 0.1, 0.1, 0.1]),
            "previous": rng.integers(0, 4, size=n),
            "poutcome": rng.choice(poutcomes, size=n),
            "y": rng.choice(["no", "yes"], size=n, p=[0.75, 0.25]),
        }
    )
    return df


def test_leakage_column_dropped_and_target_encoded() -> None:
    raw = _make_sample_raw_df(40)
    # Force an exact duplicate after dropping duration
    dup_row = raw.iloc[[0]].copy()
    dup_row["duration"] = int(dup_row["duration"].iloc[0]) + 50
    raw = pd.concat([raw, dup_row], ignore_index=True)

    prepared, audit = validate_and_prepare_dataset(raw, TrainingConfig())

    assert "duration" not in prepared.columns
    assert audit.dropped_columns == ["duration"]
    assert audit.post_leakage_exact_duplicate_rows >= 1
    assert set(prepared[TARGET_COLUMN].unique()).issubset({0, 1})


def test_stratified_splits_keep_target_excluded() -> None:
    raw = _make_sample_raw_df(120)
    prepared, _ = validate_and_prepare_dataset(raw, TrainingConfig())
    splits = split_dataset(prepared, TrainingConfig())

    assert TARGET_COLUMN not in splits.X_train.columns
    assert TARGET_COLUMN not in splits.X_val.columns
    assert TARGET_COLUMN not in splits.X_test.columns
    assert len(splits.X_train) + len(splits.X_val) + len(splits.X_test) == len(prepared)
    assert splits.y_train.sum() > 0
    assert splits.y_val.sum() > 0
    assert splits.y_test.sum() > 0


def test_feature_engineering_sentinels_and_cyclical_encoding() -> None:
    raw = _make_sample_raw_df(10).drop(columns=["duration", "y"])
    raw.loc[0, "pdays"] = -1
    raw.loc[0, "balance"] = -250
    raw.loc[1, "pdays"] = 90
    raw.loc[1, "balance"] = 1500

    eng = BankFeatureEngineer().fit(raw)
    out = eng.transform(raw)

    assert out.loc[0, "was_previously_contacted"] == 0
    assert out.loc[0, "pdays_clean"] == 0.0
    assert out.loc[0, "has_negative_balance"] == 1
    assert out.loc[0, "balance_signed_log1p"] < 0
    assert out.loc[1, "was_previously_contacted"] == 1
    assert out.loc[1, "pdays_clean"] == 90.0

    month_norm = out["month_sin"] ** 2 + out["month_cos"] ** 2
    assert np.allclose(month_norm, 1.0, atol=1e-6)


def test_preprocessor_fits_without_nan_and_preserves_shape() -> None:
    raw = _make_sample_raw_df(100)
    prepared, _ = validate_and_prepare_dataset(raw, TrainingConfig())
    splits = split_dataset(prepared, TrainingConfig())

    pre = build_preprocessor(scale_numeric=True)
    X_train_tx = pre.fit_transform(splits.X_train)
    X_test_tx = pre.transform(splits.X_test)

    assert X_train_tx.shape[1] == X_test_tx.shape[1]
    assert not np.isnan(X_train_tx).any()
    assert not np.isnan(X_test_tx).any()


def test_missing_schema_column_raises() -> None:
    raw = _make_sample_raw_df(10).drop(columns=["balance"])
    with pytest.raises(ValueError, match="Missing expected columns"):
        validate_and_prepare_dataset(raw, TrainingConfig())
