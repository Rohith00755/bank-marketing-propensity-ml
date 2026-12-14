"""Interactive CLI and web demo runner backed by the trained model artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bank_propensity.config import ARTIFACTS_DIR, OUTPUTS_DIR, REPORTS_DIR
from bank_propensity.modeling import run_training_pipeline
from bank_propensity.predict import PropensityPredictor

DEMO_PERSONAS = [
    {
        "label": "Retired repeat subscriber (Oct cellular)",
        "record": {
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
    },
    {
        "label": "Self-employed repeat contact (Aug cellular, other prior outcome)",
        "record": {
            "age": 52,
            "job": "self-employed",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": 4012,
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": 31,
            "month": "aug",
            "campaign": 3,
            "pdays": 92,
            "previous": 5,
            "poutcome": "other",
        },
    },
    {
        "label": "Over-contacted mortgaged client (May unknown channel)",
        "record": {
            "age": 41,
            "job": "blue-collar",
            "marital": "married",
            "education": "primary",
            "default": "no",
            "balance": -180,
            "housing": "yes",
            "loan": "yes",
            "contact": "unknown",
            "day": 28,
            "month": "may",
            "campaign": 6,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown",
        },
    },
]


def ensure_trained_artifacts() -> None:
    if not (ARTIFACTS_DIR / "model.joblib").exists():
        print("Trained model artifact not found; running reproducible training first...")
        run_training_pipeline()


def run_cli_demo() -> None:
    ensure_trained_artifacts()
    predictor = PropensityPredictor()
    metrics_path = REPORTS_DIR / "metrics.json"
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    champ = report["champion_model"]
    tm = report["models"][champ]["test_metrics"]

    print("=" * 72)
    print("BANK TERM-DEPOSIT PROPENSITY ML DEMO")
    print("=" * 72)
    print(
        f"Champion: {champ} | Test ROC-AUC: {tm['roc_auc']:.4f} | "
        f"Test PR-AUC: {tm['pr_auc']:.4f} | Test F1: {tm['f1']:.4f} | "
        f"Lift@10%: {tm['top_decile_lift']:.2f}x"
    )
    print(f"Decision threshold (tuned on validation F1): {predictor.threshold:.4f}\n")

    print("--- Live Persona Inference & Counterfactual Drivers ---")
    for persona in DEMO_PERSONAS:
        res = predictor.predict_one(persona["record"])
        print(f"\n[{persona['label']}]")
        print(
            f"  Probability: {res.probability * 100:5.2f}% | "
            f"Tier: {res.propensity_tier:<6} | "
            f"Decision: {'CALL' if res.predicted_subscribe else 'SKIP'}"
        )
        print(f"  Action: {res.recommended_action}")
        print("  Top drivers vs. training baseline:")
        for drv in res.top_drivers[:3]:
            sign = "+" if drv["probability_delta"] >= 0 else ""
            print(
                f"    - {drv['feature']}={drv['value']} (baseline={drv['baseline']}): "
                f"{sign}{drv['probability_delta'] * 100:.2f} pp"
            )

    samples_path = OUTPUTS_DIR / "sample_predictions.json"
    if samples_path.exists():
        samples = json.loads(samples_path.read_text(encoding="utf-8"))[:6]
        print("\n--- Held-Out Test Set Sample Predictions ---")
        for row in samples:
            print(
                f"  age={row['age']:>2} job={row['job']:<12} poutcome={row['poutcome']:<7} "
                f"prob={row['prob_subscribe']:.4f} pred={row['predicted_subscribe']} "
                f"actual={row['y_true']} tier={row['propensity_tier']}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CLI or FastAPI web demo.")
    parser.add_argument(
        "--mode",
        choices=["cli", "web"],
        default="cli",
        help="Run terminal demo or launch FastAPI web UI.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Web server host.")
    parser.add_argument("--port", type=int, default=8000, help="Web server port.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "cli":
        run_cli_demo()
    else:
        ensure_trained_artifacts()
        uvicorn.run(
            "bank_propensity.api:app",
            host=args.host,
            port=args.port,
            reload=False,
        )


if __name__ == "__main__":
    main()
