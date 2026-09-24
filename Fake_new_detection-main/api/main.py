"""
FastAPI service exposing the best-performing model (XGBoost) as a
REST API for fake news detection.

Run: uvicorn api.main:app --reload
"""

import sys
import os
import re
import string
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing import clean_text  # noqa: E402
from train import LING_COLS  # noqa: E402

app = FastAPI(
    title="Fake News Detection API",
    description="Classifies a news article as FAKE or REAL using an XGBoost model "
                "trained on TF-IDF + linguistic-style features.",
    version="1.0.0",
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf.joblib"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
model = joblib.load(os.path.join(MODELS_DIR, "xgboost.joblib"))


class Article(BaseModel):
    title: str = Field(default="", description="Article headline (optional)")
    text: str = Field(..., description="Full article body text")


class PredictionResponse(BaseModel):
    prediction: str  # "FAKE" or "REAL"
    probability_real: float
    probability_fake: float


def _engineer_ling_features(raw_text: str):
    import pandas as pd
    words = raw_text.split()
    word_count = max(len(words), 1)
    char_count = len(raw_text)
    upper_words = sum(1 for w in words if w.isupper() and len(w) > 1)
    row = {
        "char_count": char_count,
        "word_count": word_count,
        "avg_word_len": char_count / word_count,
        "exclaim_count": raw_text.count("!"),
        "question_count": raw_text.count("?"),
        "upper_word_count": upper_words,
        "upper_ratio": upper_words / word_count,
        "digit_count": sum(c.isdigit() for c in raw_text),
        "punct_count": sum(1 for c in raw_text if c in string.punctuation),
    }
    return pd.DataFrame([row], columns=LING_COLS)


@app.get("/")
def root():
    return {"status": "ok", "message": "Fake News Detection API. POST to /predict."}


@app.post("/predict", response_model=PredictionResponse)
def predict(article: Article):
    full_text = f"{article.title} {article.text}".strip()
    cleaned = clean_text(full_text)

    X_tfidf = tfidf.transform([cleaned])
    X_ling = scaler.transform(_engineer_ling_features(full_text))

    from scipy.sparse import hstack
    X = hstack([X_tfidf, X_ling]).tocsr()

    proba = model.predict_proba(X)[0]
    pred = "REAL" if proba[1] >= 0.5 else "FAKE"

    return PredictionResponse(
        prediction=pred,
        probability_real=float(proba[1]),
        probability_fake=float(proba[0]),
    )
