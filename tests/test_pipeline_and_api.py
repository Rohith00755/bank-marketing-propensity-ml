"""Integration tests for training determinism, inference validation, and FastAPI demo."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from bank_propensity import api
from bank_propensity.config import ARTIFACTS_DIR, OUTPUTS_DIR, REPORTS_DIR, TrainingConfig
from bank_propensity.data import split_dataset, validate_and_prepare_dataset
from bank_propensity.features import build_preprocessor
from bank_propensity.modeling import _compute_reference_profile
from bank_propensity.predict import PropensityPredictor


def _build_synthetic_raw_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "age": rng.integers(22, 72, size=n),
            "job": rng.choice(
                ["management", "technician", "retired", "blue-collar", "unknown"],
                size=n,
            ),
            "marital": rng.choice(["single", "married", "divorced"], size=n),
            "education": rng.choice(
                ["primary", "secondary", "tertiary", "unknown"], size=n
            ),
            "default": rng.choice(["no", "yes"], size=n, p=[0.95, 0.05]),
            "balance": rng.integers(-500, 12000, size=n),
            "housing": rng.choice(["no", "yes"], size=n),
            "loan": rng.choice(["no", "yes"], size=n, p=[0.8, 0.2]),
            "contact": rng.choice(["cellular", "telephone", "unknown"], size=n),
            "day": rng.integers(1, 29, size=n),
            "month": rng.choice(["jan", "mar", "may", "aug", "oct"], size=n),
            "duration": rng.integers(30, 900, size=n),
            "campaign": rng.integers(1, 7, size=n),
            "pdays": rng.choice([-1, 45, 120, 210], size=n, p=[0.7, 0.1, 0.1, 0.1]),
            "previous": rng.integers(0, 4, size=n),
            "poutcome": rng.choice(["unknown", "failure", "success"], size=n),
            "y": rng.choice(["no", "yes"], size=n, p=[0.75, 0.25]),
        }
    )


def _build_temp_predictor(tmp_path: Path) -> PropensityPredictor:
    raw = _build_synthetic_raw_df(120)
    prepared, _ = validate_and_prepare_dataset(raw, TrainingConfig())
    splits = split_dataset(prepared, TrainingConfig())

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(splits.X_train, splits.y_train)

    model_path = tmp_path / "model.joblib"
    meta_path = tmp_path / "model_metadata.json"
    joblib.dump(pipe, model_path)
    meta = {
        "champion_model": "logistic_regression",
        "decision_threshold": 0.35,
        "model_size_mb": 0.01,
        "raw_features": list(splits.X_train.columns),
        "reference_profile": _compute_reference_profile(splits.X_train),
        "dataset_sha256": "test-sha",
        "random_seed": 42,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return PropensityPredictor(model_path=model_path, metadata_path=meta_path)


def test_predictor_single_and_batch_outputs(tmp_path: Path) -> None:
    predictor = _build_temp_predictor(tmp_path)
    sample = {
        "age": 55,
        "job": "retired",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 3200,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 12,
        "month": "oct",
        "campaign": 1,
        "pdays": 90,
        "previous": 2,
        "poutcome": "success",
    }

    single = predictor.predict_one(sample)
    assert 0.0 <= single.probability <= 1.0
    assert single.propensity_tier in {"High", "Medium", "Low"}
    assert len(single.top_drivers) <= 5

    batch = predictor.predict_batch([sample, sample])
    assert len(batch) == 2
    assert batch[0]["probability"] == pytest.approx(single.probability, abs=1e-5)


def test_predictor_rejects_invalid_category(tmp_path: Path) -> None:
    predictor = _build_temp_predictor(tmp_path)
    bad = {
        "age": 40,
        "job": "astronaut",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 500,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 10,
        "month": "may",
        "campaign": 1,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }
    with pytest.raises(ValueError, match="Unsupported category values"):
        predictor.predict_one(bad)


def test_fastapi_endpoints_with_temp_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictor = _build_temp_predictor(tmp_path)
    api.get_predictor.cache_clear()
    monkeypatch.setattr(api, "get_predictor", lambda: predictor)

    client = TestClient(api.app)
    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "ok"

    resp_home = client.get("/")
    assert resp_home.status_code == 200
    assert "Bank Term-Deposit Propensity Scorer" in resp_home.text

    payload = {
        "age": 44,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 2400,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "oct",
        "campaign": 1,
        "pdays": 120,
        "previous": 1,
        "poutcome": "success",
    }
    resp_pred = client.post("/api/predict", json=payload)
    assert resp_pred.status_code == 200
    body = resp_pred.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["predicted_subscribe"], bool)
    assert "top_drivers" in body

    resp_batch = client.post("/api/batch-predict", json={"records": [payload, payload]})
    assert resp_batch.status_code == 200
    assert resp_batch.json()["count"] == 2


def test_saved_evaluation_artifacts_present_and_valid() -> None:
    metrics_path = REPORTS_DIR / "metrics.json"
    assert metrics_path.exists(), "reports/metrics.json must be committed or generated."
    assert (ARTIFACTS_DIR / "model.joblib").exists(), "artifacts/model.joblib must exist for out-of-the-box inference."
    assert (ARTIFACTS_DIR / "model_metadata.json").exists()
    assert (REPORTS_DIR / "MODEL_CARD.md").exists()
    assert (OUTPUTS_DIR / "sample_predictions.csv").exists()
    assert (OUTPUTS_DIR / "sample_predictions.json").exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    champ = metrics["champion_model"]
    assert metrics["dataset_audit"]["dropped_columns"] == ["duration"]
    assert metrics["models"][champ]["test_metrics"]["roc_auc"] > 0.70
    assert metrics["models"][champ]["test_metrics"]["pr_auc"] > (
        metrics["dataset_audit"]["positive_rate"] * 2.0
    )


def test_live_fastapi_against_trained_artifacts() -> None:
    assert (ARTIFACTS_DIR / "model.joblib").exists(), "artifacts/model.joblib must exist."

    api.get_predictor.cache_clear()
    client = TestClient(api.app)

    info_resp = client.get("/api/model-info")
    assert info_resp.status_code == 200
    info_json = info_resp.json()
    assert info_json["metadata"]["champion_model"] == "hist_gradient_boosting"
    assert len(info_json["sample_predictions"]) > 0

    pred_resp = client.post(
        "/api/predict",
        json={
            "age": 62,
            "job": "retired",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": 4850,
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": 14,
            "month": "oct",
            "campaign": 1,
            "pdays": 92,
            "previous": 2,
            "poutcome": "success",
        },
    )
    assert pred_resp.status_code == 200
    assert pred_resp.json()["propensity_tier"] == "High"


def test_training_determinism_on_fixed_seed() -> None:
    raw = _build_synthetic_raw_df(150)
    prepared, _ = validate_and_prepare_dataset(raw, TrainingConfig(random_seed=42))
    splits_a = split_dataset(prepared, TrainingConfig(random_seed=42))
    splits_b = split_dataset(prepared, TrainingConfig(random_seed=42))

    assert splits_a.X_train.equals(splits_b.X_train)
    assert np.array_equal(splits_a.y_test, splits_b.y_test)

    pipe_a = Pipeline(
        [
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=400, random_state=42)),
        ]
    ).fit(splits_a.X_train, splits_a.y_train)
    pipe_b = Pipeline(
        [
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=400, random_state=42)),
        ]
    ).fit(splits_b.X_train, splits_b.y_train)

    assert np.allclose(
        pipe_a.predict_proba(splits_a.X_test), pipe_b.predict_proba(splits_b.X_test)
    )
