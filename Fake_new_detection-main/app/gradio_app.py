"""
Gradio demo for the Fake News Detection model (XGBoost).

Run: python app/gradio_app.py
"""

import sys
import os
import string
import joblib
import gradio as gr
import pandas as pd
from scipy.sparse import hstack

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing import clean_text  # noqa: E402
from train import LING_COLS  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf.joblib"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
model = joblib.load(os.path.join(MODELS_DIR, "xgboost.joblib"))


def _engineer_ling_features(raw_text: str) -> pd.DataFrame:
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


def predict(title, text):
    if not text or not text.strip():
        return "Please enter some article text.", {}

    full_text = f"{title} {text}".strip()
    cleaned = clean_text(full_text)

    X_tfidf = tfidf.transform([cleaned])
    X_ling = scaler.transform(_engineer_ling_features(full_text))
    X = hstack([X_tfidf, X_ling]).tocsr()

    proba = model.predict_proba(X)[0]
    label = "REAL" if proba[1] >= 0.5 else "FAKE"
    confidence = max(proba)

    result = f"### Prediction: {'✅ REAL' if label == 'REAL' else '🚩 FAKE'}\n" \
              f"Confidence: {confidence:.1%}"
    probs = {"REAL": float(proba[1]), "FAKE": float(proba[0])}
    return result, probs


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Textbox(label="Article Title (optional)", placeholder="Enter headline..."),
        gr.Textbox(label="Article Text", lines=10, placeholder="Paste the news article text here..."),
    ],
    outputs=[
        gr.Markdown(label="Result"),
        gr.Label(label="Class Probabilities"),
    ],
    title="📰 Fake News Detector",
    description="Enter a news article's title and body text. The model (XGBoost trained on "
                "TF-IDF + linguistic style features) predicts whether it's REAL or FAKE, "
                "with a confidence score.",
    examples=[
        ["Local council approves new budget",
         "The city council voted 5-2 on Tuesday to approve a new infrastructure budget "
         "after months of public consultation, according to officials present at the meeting."],
        ["SHOCKING TRUTH they don't want you to know!!!",
         "You WONT BELIEVE what happened next!!! Share this NOW before it gets DELETED!!! "
         "The mainstream media is HIDING this from you!!!"],
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
