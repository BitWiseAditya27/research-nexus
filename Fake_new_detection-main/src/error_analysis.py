"""
Error analysis on the best model (XGBoost): false positives/negatives,
confidence of incorrect predictions, and class-specific performance.
"""

import joblib
import numpy as np
import pandas as pd

from train import transform_features


def main():
    test = pd.read_csv("data/processed/test.csv")
    test["clean_text"] = test["clean_text"].fillna("")

    tfidf = joblib.load("models/tfidf.joblib")
    svd = joblib.load("models/svd.joblib")
    scaler = joblib.load("models/scaler.joblib")
    model = joblib.load("models/xgboost.joblib")

    X_sparse, _ = transform_features(test, tfidf, svd, scaler)
    y_true = test["target"].values
    y_pred = model.predict(X_sparse)
    y_proba = model.predict_proba(X_sparse)[:, 1]

    test = test.copy()
    test["y_true"] = y_true
    test["y_pred"] = y_pred
    test["p_real"] = y_proba
    test["confidence"] = np.where(y_pred == 1, y_proba, 1 - y_proba)

    false_pos = test[(test.y_true == 0) & (test.y_pred == 1)]  # predicted REAL, actually FAKE
    false_neg = test[(test.y_true == 1) & (test.y_pred == 0)]  # predicted FAKE, actually REAL

    print(f"Total test samples: {len(test)}")
    print(f"False Positives (FAKE misclassified as REAL): {len(false_pos)}")
    print(f"False Negatives (REAL misclassified as FAKE): {len(false_neg)}")

    print("\n--- Most confident WRONG predictions (top 5) ---")
    wrong = test[test.y_true != test.y_pred].sort_values("confidence", ascending=False)
    print(wrong[["title", "y_true", "y_pred", "confidence"]].head(5).to_string(index=False))

    print("\n--- Class-specific accuracy ---")
    for cls, name in [(0, "FAKE"), (1, "REAL")]:
        subset = test[test.y_true == cls]
        acc = (subset.y_pred == cls).mean()
        print(f"  {name}: {acc:.4f} ({(subset.y_pred == cls).sum()}/{len(subset)})")

    print("\n--- Avg confidence: correct vs incorrect predictions ---")
    correct_conf = test[test.y_true == test.y_pred]["confidence"].mean()
    wrong_conf = test[test.y_true != test.y_pred]["confidence"].mean()
    print(f"  Correct predictions avg confidence: {correct_conf:.4f}")
    print(f"  Incorrect predictions avg confidence: {wrong_conf:.4f}")

    # Save misclassified samples for inspection
    wrong.to_csv("reports/misclassified_samples.csv", index=False)
    print("\nSaved misclassified samples to reports/misclassified_samples.csv")


if __name__ == "__main__":
    main()
