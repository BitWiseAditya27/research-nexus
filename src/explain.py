"""
SHAP-based explainability for the best-performing model (XGBoost).
Produces: global feature importance, SHAP summary plot, and a
worked example of an individual prediction explanation.
"""

import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import LING_COLS, transform_features


def get_feature_names(tfidf):
    tfidf_names = list(tfidf.get_feature_names_out())
    return tfidf_names + LING_COLS


def main():
    test = pd.read_csv("data/processed/test.csv")
    test["clean_text"] = test["clean_text"].fillna("")

    tfidf = joblib.load("models/tfidf.joblib")
    svd = joblib.load("models/svd.joblib")
    scaler = joblib.load("models/scaler.joblib")
    model = joblib.load("models/xgboost.joblib")

    X_sparse, _ = transform_features(test, tfidf, svd, scaler)
    X_sparse = X_sparse.tocsr()
    feature_names = get_feature_names(tfidf)

    # Subsample for SHAP speed (TreeExplainer on XGBoost handles sparse input)
    n_sample = min(300, X_sparse.shape[0])
    idx = np.random.RandomState(42).choice(X_sparse.shape[0], n_sample, replace=False)
    X_sample = X_sparse[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    # Global summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_sample.toarray(), feature_names=feature_names,
                       max_display=15, show=False)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_summary.png", dpi=150)
    plt.close()

    # Global bar plot (mean |SHAP|)
    plt.figure()
    shap.summary_plot(shap_values, X_sample.toarray(), feature_names=feature_names,
                       plot_type="bar", max_display=15, show=False)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_bar.png", dpi=150)
    plt.close()

    # Top global features by mean |SHAP|
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:20]
    top_features = pd.DataFrame({
        "feature": [feature_names[i] for i in top_idx],
        "mean_abs_shap": mean_abs_shap[top_idx],
    })
    top_features.to_csv("reports/top_shap_features.csv", index=False)
    print("Top 20 features by mean |SHAP|:")
    print(top_features.to_string(index=False))

    # Individual prediction explanation (first sample)
    single_idx = 0
    print("\n--- Individual prediction explanation (sample 0) ---")
    print("Article title:", test.iloc[idx[single_idx]]["title"])
    print("True label:", "REAL" if test.iloc[idx[single_idx]]["target"] == 1 else "FAKE")
    pred_proba = model.predict_proba(X_sample[single_idx])[0]
    print(f"Predicted P(REAL) = {pred_proba[1]:.4f}")

    contrib = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values.values[single_idx],
    }).reindex(np.abs(shap_values.values[single_idx]).argsort()[::-1][:10])
    print("Top 10 contributing features for this prediction:")
    print(contrib.to_string(index=False))
    contrib.to_csv("reports/individual_explanation_sample0.csv", index=False)

    print("\nSaved SHAP plots to reports/figures/, tables to reports/")


if __name__ == "__main__":
    main()
