"""
train_model.py
--------------
Training pipeline for the credit card fraud detection model.
Handles class imbalance, feature engineering, model selection,
and exports the final pipeline for inference.

Author: (your name)
Date: March 2025
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import joblib
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH     = "data/creditcard.csv"
MODEL_DIR     = "models/"
REPORTS_DIR   = "reports/"
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
CV_FOLDS      = 5


# ── Data Loading & Quick Sanity Checks ────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    logger.info(f"Loading dataset from {path}")
    df = pd.read_csv(path)
    logger.info(f"Shape: {df.shape}  |  Fraud rate: {df['Class'].mean():.4%}")

    # Sanity checks I always run first
    assert df.isnull().sum().sum() == 0, "Unexpected nulls — check preprocessing"
    assert "Class" in df.columns, "'Class' target column missing"
    return df


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    A few hand-crafted features on top of the PCA components.
    None of these are magic — they just capture some domain intuition
    around transaction amount and time-of-day patterns.
    """
    df = df.copy()

    # Normalise Amount (RobustScaler handles outliers better than MinMax here)
    df["Amount_log"] = np.log1p(df["Amount"])

    # Cyclical encoding for hour-of-day (Time is in seconds from first transaction)
    seconds_in_day = 86_400
    df["hour_sin"] = np.sin(2 * np.pi * (df["Time"] % seconds_in_day) / seconds_in_day)
    df["hour_cos"] = np.cos(2 * np.pi * (df["Time"] % seconds_in_day) / seconds_in_day)

    # Interaction: high-amount + unusual hour (rough proxy for suspicious combos)
    df["amount_x_hour"] = df["Amount_log"] * df["hour_sin"].abs()

    # Drop raw Amount and Time — the engineered versions are cleaner
    df.drop(columns=["Amount", "Time"], inplace=True)

    logger.info(f"Feature set size after engineering: {df.shape[1] - 1} features")
    return df


# ── Model Definitions ─────────────────────────────────────────────────────────

def get_models():
    """
    I tested five candidates during EDA; these three made the shortlist
    based on PR-AUC on the validation fold. LR is kept as a cheap baseline.
    """
    models = {
        "logistic_regression": ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(
                C=0.01, max_iter=1000, class_weight="balanced",
                solver="lbfgs", random_state=RANDOM_STATE
            )),
        ]),

        "random_forest": ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ("clf", RandomForestClassifier(
                n_estimators=400, max_depth=12,
                min_samples_leaf=4, class_weight="balanced_subsample",
                n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),

        "xgboost": ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ("clf", xgb.XGBClassifier(
                n_estimators=500, learning_rate=0.05,
                max_depth=6, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=1,          # SMOTE already balances; keep at 1
                eval_metric="aucpr",
                use_label_encoder=False,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }
    return models


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc  = average_precision_score(y_test, y_proba)

    logger.info(f"\n{'='*50}")
    logger.info(f"Model: {name}")
    logger.info(f"ROC-AUC : {roc_auc:.4f}")
    logger.info(f"PR-AUC  : {pr_auc:.4f}")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    return {
        "name":     name,
        "model":    model,
        "roc_auc":  roc_auc,
        "pr_auc":   pr_auc,
        "y_pred":   y_pred,
        "y_proba":  y_proba,
    }


def plot_results(results: list, y_test: pd.Series):
    """Save ROC and Precision-Recall curves to the reports folder."""
    os.makedirs(REPORTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        p, rec, _   = precision_recall_curve(y_test, r["y_proba"])

        axes[0].plot(fpr, tpr, label=f"{r['name']} (AUC={r['roc_auc']:.3f})")
        axes[1].plot(rec, p,   label=f"{r['name']} (AP={r['pr_auc']:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set(title="ROC Curve", xlabel="FPR", ylabel="TPR")
    axes[0].legend()

    axes[1].set(title="Precision-Recall Curve", xlabel="Recall", ylabel="Precision")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}model_comparison.png", dpi=150)
    logger.info(f"Curves saved → {REPORTS_DIR}model_comparison.png")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # 1. Load & engineer
    df = load_data(DATA_PATH)
    df = engineer_features(df)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    logger.info(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

    # 2. Train all candidates
    models  = get_models()
    results = []

    for name, pipeline in models.items():
        logger.info(f"Training {name}...")
        pipeline.fit(X_train, y_train)
        res = evaluate(name, pipeline, X_test, y_test)
        results.append(res)

    # 3. Pick best by PR-AUC (more meaningful for imbalanced data than ROC-AUC)
    best = max(results, key=lambda r: r["pr_auc"])
    logger.info(f"\n✓ Best model: {best['name']}  (PR-AUC={best['pr_auc']:.4f})")

    # 4. Persist
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = f"{MODEL_DIR}fraud_detector.pkl"
    joblib.dump(best["model"], save_path)
    logger.info(f"Model saved → {save_path}")

    # 5. Visualise
    plot_results(results, y_test)


if __name__ == "__main__":
    main()
