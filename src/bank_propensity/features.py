"""Stateless domain feature engineering and scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from bank_propensity.config import (
    MONTH_ORDER,
    ORDINAL_EDUCATION_ORDER,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
)

ENGINEERED_NUMERIC_FEATURES = (
    "age",
    "balance",
    "balance_signed_log1p",
    "day",
    "campaign",
    "pdays_clean",
    "previous",
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
    "unknown_field_count",
)

ENGINEERED_BINARY_FEATURES = (
    "was_previously_contacted",
    "has_negative_balance",
    "has_any_loan",
    "education_is_unknown",
    "contact_is_unknown",
)

ORDINAL_FEATURES = ("education",)

NOMINAL_FEATURES = (
    "job",
    "marital",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
)

_MONTH_TO_INDEX = {m: idx for idx, m in enumerate(MONTH_ORDER)}


class BankFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic, leak-free domain features from raw bank campaign columns."""

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> BankFeatureEngineer:
        self.expected_input_columns_ = list(RAW_NUMERIC_FEATURES) + list(
            RAW_CATEGORICAL_FEATURES
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        balance = pd.to_numeric(df["balance"], errors="raise").astype(float)
        pdays = pd.to_numeric(df["pdays"], errors="raise").astype(float)
        day = pd.to_numeric(df["day"], errors="raise").astype(float)

        df["balance_signed_log1p"] = np.sign(balance) * np.log1p(np.abs(balance))
        df["was_previously_contacted"] = (pdays != -1).astype(int)
        df["pdays_clean"] = np.where(pdays == -1, 0.0, pdays)
        df["has_negative_balance"] = (balance < 0).astype(int)
        df["has_any_loan"] = (
            (df["housing"].astype(str) == "yes") | (df["loan"].astype(str) == "yes")
        ).astype(int)

        df["education_is_unknown"] = (df["education"].astype(str) == "unknown").astype(
            int
        )
        df["contact_is_unknown"] = (df["contact"].astype(str) == "unknown").astype(int)

        unknown_cols = [c for c in ("job", "education", "contact", "poutcome") if c in df]
        df["unknown_field_count"] = sum(
            (df[c].astype(str) == "unknown").astype(int) for c in unknown_cols
        )

        month_idx = df["month"].astype(str).map(_MONTH_TO_INDEX).fillna(0).astype(float)
        month_angle = 2.0 * np.pi * month_idx / 12.0
        df["month_sin"] = np.sin(month_angle)
        df["month_cos"] = np.cos(month_angle)

        day_angle = 2.0 * np.pi * (day - 1.0) / 31.0
        df["day_sin"] = np.sin(day_angle)
        df["day_cos"] = np.cos(day_angle)

        return df


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Create the full preprocessing pipeline (fitted on training split only)."""
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    ordinal_transformer = Pipeline(
        steps=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[list(ORDINAL_EDUCATION_ORDER)],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("scaler", StandardScaler() if scale_numeric else "passthrough"),
        ]
    )
    nominal_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(ENGINEERED_NUMERIC_FEATURES)),
            ("bin", "passthrough", list(ENGINEERED_BINARY_FEATURES)),
            ("ord", ordinal_transformer, list(ORDINAL_FEATURES)),
            ("cat", nominal_transformer, list(NOMINAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("engineer", BankFeatureEngineer()),
            ("transform", column_transformer),
        ]
    )
