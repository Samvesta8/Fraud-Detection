"""
predict.py
----------
Loads the saved fraud detection pipeline and runs inference
on a CSV of new transactions or a single JSON record.

Usage:
    python src/predict.py --input data/new_transactions.csv --output results/predictions.csv
    python src/predict.py --json '{"V1": -1.35, "V2": -0.07, ..., "Amount": 149.62}'
"""

import argparse
import json
import logging
import sys

import joblib
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = "models/fraud_detector.pkl"
THRESHOLD  = 0.50   # tune this in production based on acceptable FPR


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror of the same function in train_model.py — keep in sync."""
    df = df.copy()
    df["Amount_log"] = np.log1p(df["Amount"])
    seconds_in_day   = 86_400
    df["hour_sin"]   = np.sin(2 * np.pi * (df["Time"] % seconds_in_day) / seconds_in_day)
    df["hour_cos"]   = np.cos(2 * np.pi * (df["Time"] % seconds_in_day) / seconds_in_day)
    df["amount_x_hour"] = df["Amount_log"] * df["hour_sin"].abs()
    df.drop(columns=["Amount", "Time"], inplace=True)
    return df


def load_model(path: str):
    logger.info(f"Loading model from {path}")
    return joblib.load(path)


def predict_batch(model, input_path: str, output_path: str):
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} transactions from {input_path}")

    X = engineer_features(df)
    probas = model.predict_proba(X)[:, 1]
    flags  = (probas >= THRESHOLD).astype(int)

    df["fraud_probability"] = probas.round(4)
    df["fraud_flag"]        = flags
    df.to_csv(output_path, index=False)

    n_fraud = flags.sum()
    logger.info(f"Flagged {n_fraud}/{len(df)} transactions as potentially fraudulent")
    logger.info(f"Results written → {output_path}")


def predict_single(model, raw_json: str):
    record = json.loads(raw_json)
    df     = pd.DataFrame([record])
    X      = engineer_features(df)
    proba  = model.predict_proba(X)[0, 1]
    flag   = int(proba >= THRESHOLD)

    print(json.dumps({
        "fraud_probability": round(float(proba), 4),
        "fraud_flag":        flag,
        "verdict":           "FRAUD" if flag else "LEGITIMATE",
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Fraud detection inference")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input",  help="Path to CSV of transactions")
    group.add_argument("--json",   help="Single transaction as a JSON string")
    parser.add_argument("--output", default="results/predictions.csv",
                        help="Output path for batch predictions")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="Decision threshold (default: 0.50)")
    args = parser.parse_args()

    global THRESHOLD
    THRESHOLD = args.threshold

    model = load_model(MODEL_PATH)

    if args.input:
        predict_batch(model, args.input, args.output)
    else:
        predict_single(model, args.json)


if __name__ == "__main__":
    main()
