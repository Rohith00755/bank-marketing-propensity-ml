"""FastAPI inference server and interactive web demo UI."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from bank_propensity.config import (
    ALLOWED_CATEGORIES,
    OUTPUTS_DIR,
    REPORTS_DIR,
)
from bank_propensity.predict import PropensityPredictor

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class ClientProfileRequest(BaseModel):
    """Validated pre-call client & campaign attributes (call duration excluded)."""

    age: int = Field(ge=18, le=100, examples=[42])
    job: Literal[
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ] = "management"
    marital: Literal["divorced", "married", "single"] = "married"
    education: Literal["unknown", "primary", "secondary", "tertiary"] = "tertiary"
    default: Literal["no", "yes"] = "no"
    balance: float = Field(ge=-20000, le=500000, examples=[2400])
    housing: Literal["no", "yes"] = "no"
    loan: Literal["no", "yes"] = "no"
    contact: Literal["cellular", "telephone", "unknown"] = "cellular"
    day: int = Field(ge=1, le=31, examples=[15])
    month: Literal[
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    ] = "oct"
    campaign: int = Field(ge=1, le=100, examples=[1])
    pdays: int = Field(ge=-1, le=1000, examples=[180])
    previous: int = Field(ge=0, le=300, examples=[2])
    poutcome: Literal["failure", "other", "success", "unknown"] = "success"
    threshold_override: float | None = Field(default=None, gt=0.0, lt=1.0)


class BatchPredictRequest(BaseModel):
    records: list[ClientProfileRequest] = Field(min_length=1, max_length=500)
    threshold_override: float | None = Field(default=None, gt=0.0, lt=1.0)


@lru_cache(maxsize=1)
def get_predictor() -> PropensityPredictor:
    return PropensityPredictor()


app = FastAPI(
    title="Bank Term-Deposit Propensity API",
    description=(
        "Pre-call subscription propensity prediction trained on the public UCI Bank "
        "Marketing dataset (call duration excluded to prevent target leakage)."
    ),
    version="0.1.0",
)


@app.get("/", response_class=HTMLResponse)
def serve_demo_ui() -> HTMLResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=500, detail="Demo UI template not found.")
    return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    predictor = get_predictor()
    return {
        "status": "ok",
        "champion_model": str(predictor.metadata["champion_model"]),
    }


@app.get("/api/model-info")
def model_info() -> dict:
    predictor = get_predictor()
    metrics_file = REPORTS_DIR / "metrics.json"
    samples_file = OUTPUTS_DIR / "sample_predictions.json"

    metrics_summary = {}
    if metrics_file.exists():
        full_report = json.loads(metrics_file.read_text(encoding="utf-8"))
        champ = full_report["champion_model"]
        metrics_summary = {
            "champion_model": champ,
            "dataset_audit": full_report["dataset_audit"],
            "test_metrics": full_report["models"][champ]["test_metrics"],
            "bootstrap_ci95": full_report["champion_bootstrap_ci95"],
            "model_comparison": {
                name: info["test_metrics"]
                for name, info in full_report["models"].items()
            },
        }

    samples = []
    if samples_file.exists():
        samples = json.loads(samples_file.read_text(encoding="utf-8"))[:9]

    return {
        "metadata": predictor.metadata,
        "allowed_categories": {k: list(v) for k, v in ALLOWED_CATEGORIES.items()},
        "evaluation": metrics_summary,
        "sample_predictions": samples,
    }


@app.post("/api/predict")
def predict_single(payload: ClientProfileRequest) -> dict:
    predictor = get_predictor()
    data = payload.model_dump(exclude={"threshold_override"})
    result = predictor.predict_one(data, threshold_override=payload.threshold_override)
    return result.to_dict()


@app.post("/api/batch-predict")
def predict_batch(payload: BatchPredictRequest) -> dict:
    predictor = get_predictor()
    records = [r.model_dump(exclude={"threshold_override"}) for r in payload.records]
    results = predictor.predict_batch(
        records, threshold_override=payload.threshold_override
    )
    return {"count": len(results), "predictions": results}
