"""
Research Nexus – RAG-Based Fake News Detection (Streamlit App)
"""

import os
import sys
import joblib
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.rag_verifier import RAGVerifier

MODELS_DIR = os.path.join(ROOT_DIR, "models")

st.set_page_config(
    page_title="Research Nexus – Fake News Detection",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf.joblib"))
    svd = joblib.load(os.path.join(MODELS_DIR, "svd.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    xgb = joblib.load(os.path.join(MODELS_DIR, "xgboost.joblib"))
    verifier = RAGVerifier()
    return tfidf, svd, scaler, xgb, verifier


def predict_article(text: str, tfidf, svd, scaler, model):
    vec = tfidf.transform([text])
    reduced = svd.transform(vec)
    scaled = scaler.transform(reduced)
    pred = int(model.predict(scaled)[0])
    proba = float(model.predict_proba(scaled)[0][pred])
    label = "REAL" if pred == 1 else "FAKE"
    return label, proba


st.title("Research Nexus – RAG-Based Fake News Detection")
st.markdown(
    "End-to-end NLP classification (**XGBoost + TF-IDF**) paired with a "
    "**Retrieval-Augmented Generation (RAG)** evidence verification layer."
)

tfidf, svd, scaler, xgb_model, rag_verifier = load_artifacts()

article_text = st.text_area(
    "Paste a news article or claim to verify:",
    height=180,
    placeholder="Enter news headline or article body...",
)

if st.button("Analyze & Verify", type="primary"):
    if not article_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        label, confidence = predict_article(article_text, tfidf, svd, scaler, xgb_model)
        col1, col2 = st.columns(2)
        with col1:
            if label == "REAL":
                st.success(f"Prediction: **{label}** ({confidence:.2%} confidence)")
            else:
                st.error(f"Prediction: **{label}** ({confidence:.2%} confidence)")
        with col2:
            st.metric("Model", "XGBoost (93.07% Acc | 0.9769 ROC-AUC)")

        st.subheader("RAG Evidence Retrieval")
        evidence = rag_verifier.retrieve(article_text, top_k=3)
        for item in evidence:
            with st.expander(f"{item.source} — {item.title} (Similarity: {item.similarity:.3f})"):
                st.write(item.snippet)
