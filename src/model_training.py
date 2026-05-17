"""
model_training.py
-----------------
Trains a Logistic Regression baseline and a Random Forest model.

On imbalanced fraud data (~0.17% fraud rate), PR-AUC and F1 are
better indicators of real model quality than ROC-AUC alone.
Best-model selection uses PR-AUC as primary, F1 as tiebreaker.

Outputs:
  models/random_forest.pkl
  reports/model_metrics.csv
  reports/roc_curve_data.csv
  reports/pr_curve_data.csv
  reports/pred_probas.csv

Run:
  python -m src.model_training
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

from src.data_loader import get_features_and_target, load_raw_data, split_train_test
from src.utils import ensure_dirs, save_csv

MODELS_DIR   = "models"
REPORTS_DIR  = "reports"
MODEL_PATH   = os.path.join(MODELS_DIR,  "random_forest.pkl")
METRICS_PATH = os.path.join(REPORTS_DIR, "model_metrics.csv")
ROC_PATH     = os.path.join(REPORTS_DIR, "roc_curve_data.csv")
PR_PATH      = os.path.join(REPORTS_DIR, "pr_curve_data.csv")
PROBA_PATH   = os.path.join(REPORTS_DIR, "pred_probas.csv")


def _evaluate(name: str, model, X_test, y_test) -> tuple[dict, np.ndarray]:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "model":     name,
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
        "pr_auc":    round(average_precision_score(y_test, y_proba), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    print(
        f"  [{name}]  ROC-AUC={metrics['roc_auc']}  "
        f"PR-AUC={metrics['pr_auc']}  F1={metrics['f1']}  "
        f"Recall={metrics['recall']}"
    )
    return metrics, y_proba


def run() -> None:
    ensure_dirs(MODELS_DIR, REPORTS_DIR)

    df = load_raw_data()
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    print(f"\n[training] Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"[training] Fraud rate in test: {y_test.mean():.4%}\n")

    # Logistic Regression needs scaled features
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print("[training] Fitting Logistic Regression ...")
    lr = LogisticRegression(max_iter=1000, class_weight="balanced",
                            random_state=42, solver="lbfgs")
    lr.fit(X_train_sc, y_train)
    lr_metrics, lr_proba = _evaluate("Logistic Regression", lr, X_test_sc, y_test)

    print("\n[training] Fitting Random Forest ...")
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_metrics, rf_proba = _evaluate("Random Forest", rf, X_test, y_test)

    save_csv(pd.DataFrame([lr_metrics, rf_metrics]), METRICS_PATH)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(rf, f)
    print(f"[training] Saved model -> {MODEL_PATH}")

    # Best model: PR-AUC primary, F1 tiebreaker
    all_metrics = [lr_metrics, rf_metrics]
    all_probas  = {"Logistic Regression": lr_proba, "Random Forest": rf_proba}
    best        = max(all_metrics, key=lambda m: (m["pr_auc"], m["f1"]))
    best_proba  = all_probas[best["model"]]
    print(f"\n[training] Best model: {best['model']} "
          f"(PR-AUC={best['pr_auc']}, F1={best['f1']})")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, best_proba)
    save_csv(pd.DataFrame({"fpr": fpr, "tpr": tpr}), ROC_PATH)

    # Precision-Recall curve
    prec, rec, pr_thresh = precision_recall_curve(y_test, best_proba)
    save_csv(pd.DataFrame({
        "precision": prec,
        "recall":    rec,
        "threshold": np.append(pr_thresh, np.nan),
    }), PR_PATH)

    # Probability scores for histogram
    save_csv(pd.DataFrame({
        "y_true":  y_test.values,
        "y_proba": best_proba,
        "model":   best["model"],
    }), PROBA_PATH)

    print("[training] Done.\n")


if __name__ == "__main__":
    run()
