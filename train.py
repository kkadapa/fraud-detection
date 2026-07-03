"""
train.py
--------
End-to-end pipeline for the credit card fraud detection project:

  1. Load data
  2. Train/test split (80/20, STRATIFIED because classes are imbalanced)
  3. Scale Time & Amount (tree models don't need it, Logistic Regression does)
  4. Train 3 models: Logistic Regression, Random Forest, XGBoost
  5. Evaluate with metrics that matter for imbalanced data:
     precision, recall, F1, ROC-AUC, and PR-AUC (average precision)
     -> accuracy is intentionally NOT the headline metric here, and the
        README explains why (99.8% "accuracy" is trivial to get by
        predicting "not fraud" every time).
  6. Save the best model (by PR-AUC) to models/best_model.joblib
"""

import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def build_models(scale_pos_weight: float) -> dict:
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",   # handles imbalance without resampling
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,  # key lever for imbalance in XGBoost
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return models


def evaluate(name, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "pr_auc": round(average_precision_score(y_test, y_proba), 4),
    }

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, digits=4, target_names=["legit", "fraud"]))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, y_pred))
    print("Summary:", metrics)
    return metrics


def main(data_path: str, out_dir: str):
    df = load_data(data_path)
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Stratified 80/20 split — stratify is essential here or a random split
    # could easily land very few (or zero) fraud cases in the test set.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Scale Time & Amount only (V1-V28 are already PCA-scaled in the real
    # dataset; our synthetic V-features are already standardized too)
    scaler = StandardScaler()
    for col in ["Time", "Amount"]:
        X_train[col] = scaler.fit_transform(X_train[[col]])
        X_test[col] = scaler.transform(X_test[[col]])

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    results = []
    fitted = {}
    for name, model in build_models(scale_pos_weight).items():
        model.fit(X_train, y_train)
        fitted[name] = model
        results.append(evaluate(name, model, X_test, y_test))

    if not HAS_XGB:
        print("\n[!] xgboost not installed in this environment — skipped. "
              "`pip install -r requirements.txt` locally to include it.")

    best = max(results, key=lambda r: r["pr_auc"])
    best_model = fitted[best["model"]]
    print(f"\nBest model by PR-AUC: {best['model']} ({best['pr_auc']})")

    joblib.dump(best_model, f"{out_dir}/best_model.joblib")
    joblib.dump(scaler, f"{out_dir}/scaler.joblib")
    with open(f"{out_dir}/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved model + metrics to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()
    main(args.data, args.out)
