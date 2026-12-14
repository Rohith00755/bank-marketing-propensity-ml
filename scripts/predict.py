"""Batch or single-record CLI inference script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bank_propensity.predict import PropensityPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the trained model.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", type=str, help="Single JSON client record.")
    group.add_argument("--input-csv", type=Path, help="Input CSV path for batch scoring.")
    parser.add_argument("--output-csv", type=Path, help="Optional output CSV path.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional decision threshold override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = PropensityPredictor()

    if args.json:
        record = json.loads(args.json)
        res = predictor.predict_one(record, threshold_override=args.threshold)
        print(json.dumps(res.to_dict(), indent=2))
        return

    df = pd.read_csv(args.input_csv)
    preds = predictor.predict_batch(
        df.to_dict(orient="records"), threshold_override=args.threshold
    )
    out_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(preds)], axis=1)
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.output_csv, index=False)
        print(f"Saved {len(out_df)} predictions to {args.output_csv}")
    else:
        print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
