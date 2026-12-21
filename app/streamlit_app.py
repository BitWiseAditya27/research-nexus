"""
Research Nexus – AI Stock Market Research & Verification Platform (Streamlit App)
"""

import os
import sys
import joblib
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.rag_verifier import FinancialRAG, analyze_sentiment

MODELS_DIR = os.path.join(ROOT_DIR, "models")

st.set_page_config(
    page_title="Research Nexus – Stock Market Research & RAG",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf.joblib"))
    svd = joblib.load(os.path.join(MODELS_DIR, "svd.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    xgb = joblib.load(os.path.join(MODELS_DIR, "xgboost.joblib"))
    rag = FinancialRAG()
    return tfidf, svd, scaler, xgb, rag


def predict_credibility(text: str, tfidf, svd, scaler, model):
    vec = tfidf.transform([text])
    reduced = svd.transform(vec)
    scaled = scaler.transform(reduced)
    pred = int(model.predict(scaled)[0])
    proba = float(model.predict_proba(scaled)[0][pred])
    label = "VERIFIED / CREDIBLE" if pred == 1 else "UNVERIFIED / SPECULATIVE"
    return label, proba


st.title("📈 Research Nexus – Stock Market Research & Verification")
st.markdown(
    "NLP Credibility Classifier (**XGBoost + TF-IDF**), **Financial Sentiment**, "
    "and **RAG Evidence Retrieval** over market filings & reports."
)

tfidf, svd, scaler, xgb_model, rag_engine = load_artifacts()

with st.sidebar:
    st.header("Upload Company Filing / Report")
    uploaded = st.file_uploader("Upload `.txt` or `.md` report to index in RAG", type=["txt", "md"])
    if uploaded is not None:
        content = uploaded.read().decode("utf-8", errors="ignore")
        chunks = [c.strip() for c in content.split("\n\n") if len(c.strip()) > 40]
        if chunks:
            rag_engine.add_documents([
                {"source": uploaded.name, "title": f"Section {i+1}", "snippet": chunk[:400]}
                for i, chunk in enumerate(chunks[:20])
            ])
            st.success(f"Indexed {min(len(chunks), 20)} sections from {uploaded.name}")

tab1, tab2 = st.tabs(["🔍 Market News & Sentiment", "📚 Stock Research Q&A (RAG)"])

with tab1:
    news_text = st.text_area(
        "Paste market news, earnings headline, or rumor:",
        height=160,
        placeholder="e.g., Company X reported 18% YoY revenue growth and announced a share buyback...",
    )
    if st.button("Analyze News & Sentiment", type="primary"):
        if not news_text.strip():
            st.warning("Please enter market text to analyze.")
        else:
            cred_label, conf = predict_credibility(news_text, tfidf, svd, scaler, xgb_model)
            sentiment, sent_score = analyze_sentiment(news_text)

            c1, c2, c3 = st.columns(3)
            c1.metric("Credibility (XGBoost)", cred_label, f"{conf:.1%} conf")
            c2.metric("Market Sentiment", sentiment, f"{sent_score:+.2f}")
            c3.metric("Model ROC-AUC", "0.9769", "93.07% Acc")

            st.subheader("RAG Supporting Evidence")
            for item in rag_engine.retrieve(news_text, top_k=3):
                with st.expander(f"{item.source} — {item.title} (Similarity: {item.similarity:.3f})"):
                    st.write(item.snippet)

with tab2:
    query = st.text_input(
        "Ask a stock research question:",
        placeholder="e.g., What is the outlook on interest rates and free cash flow?",
    )
    if st.button("Search Filings & Reports"):
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            results = rag_engine.retrieve(query, top_k=3)
            for item in results:
                with st.expander(f"{item.source} — {item.title} (Similarity: {item.similarity:.3f})", expanded=True):
                    st.write(item.snippet)
