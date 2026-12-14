"""Inference service, input validation, and counterfactual feature attribution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from bank_propensity.config import (
    ALLOWED_CATEGORIES,
    ARTIFACTS_DIR,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
)


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output with propensity tier and local feature drivers."""

    probability: float
    predicted_subscribe: bool
    threshold: float
    propensity_tier: str
    recommended_action: str
    top_drivers: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "probability": round(self.probability, 5),
            "predicted_subscribe": self.predicted_subscribe,
            "threshold": round(self.threshold, 5),
            "propensity_tier": self.propensity_tier,
            "recommended_action": self.recommended_action,
            "top_drivers": self.top_drivers,
        }


class PropensityPredictor:
    """Loads serialized sklearn pipeline and produces calibrated predictions + explanations."""

    def __init__(
        self,
        model_path: Path = ARTIFACTS_DIR / "model.joblib",
        metadata_path: Path = ARTIFACTS_DIR / "model_metadata.json",
    ) -> None:
        if not model_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Model artifacts missing at {model_path}. Run `python scripts/train.py` first."
            )
        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.threshold = float(self.metadata["decision_threshold"])
        self.reference_profile: dict[str, Any] = self.metadata["reference_profile"]
        self.expected_features: list[str] = list(RAW_NUMERIC_FEATURES) + list(
            RAW_CATEGORICAL_FEATURES
        )

    def _validate_records(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        if not records:
            raise ValueError("Input records list must not be empty.")
        df = pd.DataFrame(records)
        missing = [c for c in self.expected_features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input fields: {missing}")
        df = df[self.expected_features].copy()

        for col in RAW_NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="raise")
        for col in RAW_CATEGORICAL_FEATURES:
            df[col] = df[col].astype(str)
            invalid = sorted(set(df[col].unique()) - set(ALLOWED_CATEGORIES[col]))
            if invalid:
                raise ValueError(
                    f"Unsupported category values for '{col}': {invalid}. "
                    f"Allowed: {ALLOWED_CATEGORIES[col]}"
                )
        return df

    def _explain_single(
        self, row_dict: dict[str, Any], actual_prob: float, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Measure probability shift when each raw feature is replaced by training reference."""
        counterfactual_rows = []
        changed_cols = []
        for col in self.expected_features:
            if row_dict[col] == self.reference_profile[col]:
                continue
            cf = dict(row_dict)
            cf[col] = self.reference_profile[col]
            counterfactual_rows.append(cf)
            changed_cols.append(col)

        if not counterfactual_rows:
            return []

        cf_df = pd.DataFrame(counterfactual_rows)[self.expected_features]
        cf_probs = self.pipeline.predict_proba(cf_df)[:, 1]
        drivers = []
        for col, cf_prob in zip(changed_cols, cf_probs):
            delta = float(actual_prob - cf_prob)
            drivers.append(
                {
                    "feature": col,
                    "value": row_dict[col],
                    "baseline": self.reference_profile[col],
                    "probability_delta": round(delta, 5),
                    "direction": "increases" if delta >= 0 else "decreases",
                }
            )
        drivers.sort(key=lambda d: abs(float(d["probability_delta"])), reverse=True)
        return drivers[:top_k]

    def predict_one(
        self,
        record: dict[str, Any],
        threshold_override: float | None = None,
    ) -> PredictionResult:
        """Predict subscription propensity and top local feature drivers for one client."""
        df = self._validate_records([record])
        prob = float(self.pipeline.predict_proba(df)[0, 1])
        threshold = float(
            threshold_override if threshold_override is not None else self.threshold
        )
        predicted = prob >= threshold
        if prob >= 0.50:
            tier = "High"
            action = "Prioritize outbound advisor outreach (top propensity segment)."
        elif predicted:
            tier = "Medium"
            action = "Include in standard targeted campaign queue."
        else:
            tier = "Low"
            action = "Hold from manual outbound calls; route to low-cost digital channel."

        normalized_row = df.iloc[0].to_dict()
        drivers = self._explain_single(normalized_row, prob, top_k=5)
        return PredictionResult(
            probability=prob,
            predicted_subscribe=predicted,
            threshold=threshold,
            propensity_tier=tier,
            recommended_action=action,
            top_drivers=drivers,
        )

    def predict_batch(
        self,
        records: list[dict[str, Any]],
        threshold_override: float | None = None,
    ) -> list[dict[str, Any]]:
        """Score a batch of raw client records deterministically."""
        df = self._validate_records(records)
        probs = self.pipeline.predict_proba(df)[:, 1]
        threshold = float(
            threshold_override if threshold_override is not None else self.threshold
        )
        results: list[dict[str, Any]] = []
        for prob in probs:
            p = float(prob)
            tier = "High" if p >= 0.50 else ("Medium" if p >= threshold else "Low")
            results.append(
                {
                    "probability": round(p, 5),
                    "predicted_subscribe": p >= threshold,
                    "threshold": round(threshold, 5),
                    "propensity_tier": tier,
                }
            )
        return results
