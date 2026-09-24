"""
Trains Logistic Regression, Random Forest, XGBoost, and TabPFN on the same
TF-IDF + engineered-feature representation of the Fake News dataset, and
saves fitted artifacts (vectorizer, SVD, scaler, models) to models/.
"""

import time
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

LING_COLS = [
    "char_count", "word_count", "avg_word_len", "exclaim_count",
    "question_count", "upper_word_count", "upper_ratio", "digit_count", "punct_count",
]


def build_feature_pipeline(train_df, n_tfidf=3000, n_svd=100):
    """Fit TF-IDF + SVD + scaler on TRAIN ONLY, return fitted transformers."""
    tfidf = TfidfVectorizer(max_features=n_tfidf, stop_words="english", ngram_range=(1, 2))
    tfidf.fit(train_df["clean_text"])

    X_tfidf_train = tfidf.transform(train_df["clean_text"])

    svd = TruncatedSVD(n_components=n_svd, random_state=42)
    svd.fit(X_tfidf_train)

    scaler = StandardScaler()
    scaler.fit(train_df[LING_COLS])

    return tfidf, svd, scaler


def transform_features(df, tfidf, svd, scaler):
    """Apply fitted transformers to produce a dense feature matrix."""
    X_tfidf = tfidf.transform(df["clean_text"])
    X_svd = svd.transform(X_tfidf)  # dense, n_svd dims -- used for TabPFN (needs low-dim dense input)
    X_ling = scaler.transform(df[LING_COLS])
    X_dense = np.hstack([X_svd, X_ling])  # for TabPFN / dense-friendly models

    X_full_sparse = hstack([X_tfidf, df[LING_COLS].values])  # for LR/RF/XGB (full TF-IDF + ling)
    return X_full_sparse, X_dense


def main():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")

    for d in (train, val, test):
        d["clean_text"] = d["clean_text"].fillna("")

    print("Fitting TF-IDF + SVD + scaler on train...")
    tfidf, svd, scaler = build_feature_pipeline(train)

    Xtr_sparse, Xtr_dense = transform_features(train, tfidf, svd, scaler)
    Xval_sparse, Xval_dense = transform_features(val, tfidf, svd, scaler)
    Xte_sparse, Xte_dense = transform_features(test, tfidf, svd, scaler)

    ytr, yval, yte = train["target"].values, val["target"].values, test["target"].values

    joblib.dump(tfidf, "models/tfidf.joblib")
    joblib.dump(svd, "models/svd.joblib")
    joblib.dump(scaler, "models/scaler.joblib")
    np.save("models/Xte_dense.npy", Xte_dense)
    np.save("models/yte.npy", yte)

    results = {}

    # 1. Logistic Regression (full TF-IDF + ling features, sparse)
    print("Training Logistic Regression...")
    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(Xtr_sparse, ytr)
    results["Logistic Regression"] = {"model": lr, "X_test": Xte_sparse, "train_time": time.time() - t0}
    joblib.dump(lr, "models/logistic_regression.joblib")

    # 2. Random Forest (full TF-IDF + ling features, sparse)
    print("Training Random Forest...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, n_jobs=-1, random_state=42)
    rf.fit(Xtr_sparse, ytr)
    results["Random Forest"] = {"model": rf, "X_test": Xte_sparse, "train_time": time.time() - t0}
    joblib.dump(rf, "models/random_forest.joblib")

    # 3. XGBoost (full TF-IDF + ling features, sparse)
    print("Training XGBoost...")
    t0 = time.time()
    xgb = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    xgb.fit(Xtr_sparse, ytr)
    results["XGBoost"] = {"model": xgb, "X_test": Xte_sparse, "train_time": time.time() - t0}
    joblib.dump(xgb, "models/xgboost.joblib")

    # 4. TabPFN (needs low-dim DENSE input -> SVD(100) + ling features = 109 dims)
    # NOTE: TabPFN downloads its pretrained weights from a gated HuggingFace repo on
    # first use. In sandboxed/offline environments without HuggingFace access, this
    # step will fail with a TabPFNHuggingFaceGatedRepoError. Run this locally (after
    # accepting the license at huggingface.co/Prior-Labs/tabpfn_3 and `hf auth login`)
    # to reproduce the TabPFN row of the results table.
    print("Training TabPFN...")
    try:
        from tabpfn import TabPFNClassifier
        t0 = time.time()
        max_n = 3000  # TabPFN v2 has a training-size cap; subsample train set if needed
        if len(Xtr_dense) > max_n:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(Xtr_dense), max_n, replace=False)
            Xtr_dense_sub, ytr_sub = Xtr_dense[idx], ytr[idx]
        else:
            Xtr_dense_sub, ytr_sub = Xtr_dense, ytr

        tabpfn = TabPFNClassifier(device="cpu")
        tabpfn.fit(Xtr_dense_sub, ytr_sub)
        results["TabPFN"] = {"model": tabpfn, "X_test": Xte_dense, "train_time": time.time() - t0}
        joblib.dump(tabpfn, "models/tabpfn.joblib")
    except Exception as e:
        print(f"  [SKIPPED] TabPFN could not be trained in this environment: {e}")
        print("  Run this script locally with HuggingFace access to include TabPFN.")

    joblib.dump({"yte": yte}, "models/labels.joblib")
    joblib.dump({k: v["train_time"] for k, v in results.items()}, "models/train_times.joblib")

    print("\nAll models trained and saved to models/")
    for name, r in results.items():
        print(f"  {name}: {r['train_time']:.2f}s")


if __name__ == "__main__":
    main()
