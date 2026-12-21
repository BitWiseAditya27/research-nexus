"""
Evaluates all trained models on the held-out test set and prints/saves
a comparison table (Accuracy, Precision, Recall, F1, ROC-AUC) plus
confusion matrices.
"""

import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

from train import LING_COLS, transform_features


def load_test_data():
    test = pd.read_csv("data/processed/test.csv")
    test["clean_text"] = test["clean_text"].fillna("")
    tfidf = joblib.load("models/tfidf.joblib")
    svd = joblib.load("models/svd.joblib")
    scaler = joblib.load("models/scaler.joblib")
    X_sparse, X_dense = transform_features(test, tfidf, svd, scaler)
    y = test["target"].values
    return X_sparse, X_dense, y


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        auc = np.nan

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": auc,
    }
    cm = confusion_matrix(y_test, y_pred)
    return metrics, cm, y_pred


def main():
    X_sparse, X_dense, y_test = load_test_data()

    model_files = {
        "Logistic Regression": ("models/logistic_regression.joblib", X_sparse),
        "Random Forest": ("models/random_forest.joblib", X_sparse),
        "XGBoost": ("models/xgboost.joblib", X_sparse),
        "TabPFN": ("models/tabpfn.joblib", X_dense),
    }

    all_metrics = {}
    all_cms = {}

    for name, (path, X_test) in model_files.items():
        try:
            model = joblib.load(path)
        except FileNotFoundError:
            print(f"[SKIP] {name}: model file not found ({path}).")
            continue
        metrics, cm, y_pred = evaluate_model(name, model, X_test, y_test)
        all_metrics[name] = metrics
        all_cms[name] = cm.tolist()
        print(f"\n=== {name} ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        print("  Confusion Matrix:\n", cm)
        print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))

    results_df = pd.DataFrame(all_metrics).T
    results_df = results_df[["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]]
    results_df.to_csv("reports/results_table.csv")
    with open("reports/confusion_matrices.json", "w") as f:
        json.dump(all_cms, f, indent=2)

    print("\n\n=== FINAL COMPARISON TABLE ===")
    print(results_df.round(4).to_string())
    print("\nSaved to reports/results_table.csv")


if __name__ == "__main__":
    main()
