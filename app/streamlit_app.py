"""
Research Nexus – Institutional Stock Market Research & Verification Terminal
"""

import os
import sys
import string
import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.rag_verifier import FinancialRAG, analyze_sentiment
from src.preprocessing import clean_text
from src.train import LING_COLS

MODELS_DIR = os.path.join(ROOT_DIR, "models")
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")

st.set_page_config(
    page_title="Research Nexus | Market Intelligence Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a sleek, institutional-grade UI
st.markdown(
    """
    <style>
    .nexus-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 1.5rem;
    }
    .nexus-title {
        color: #f8fafc;
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .nexus-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 0.35rem;
    }
    .evidence-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
    }
    .badge-verified {
        background-color: #064e3b;
        color: #34d399;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-unverified {
        background-color: #7f1d1d;
        color: #fca5a5;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts(corpus_version: int = 2):
    tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    xgb = joblib.load(os.path.join(MODELS_DIR, "xgboost.joblib"))
    rag = FinancialRAG()
    return tfidf, scaler, xgb, rag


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


def predict_credibility(text: str, tfidf, scaler, model):
    cleaned = clean_text(text)
    x_tfidf = tfidf.transform([cleaned])
    x_ling = scaler.transform(_engineer_ling_features(text))
    x_combined = hstack([x_tfidf, x_ling]).tocsr()
    proba = model.predict_proba(x_combined)[0]
    pred = int(proba[1] >= 0.5)
    conf = float(max(proba))
    label = "VERIFIED" if pred == 1 else "SPECULATIVE"
    return label, conf


tfidf, scaler, xgb_model, rag_engine = load_artifacts()

PRESETS = {
    "Select a sample...": "",
    "Earnings Beat & Buyback": (
        "TechCorp reported 18% YoY revenue growth driven by enterprise cloud demand, "
        "beating consensus estimates. Operating margins expanded 140 bps and the board "
        "approved a $2B share buyback and interim dividend."
    ),
    "Unverified Merger Rumor": (
        "BREAKING: Secret sources claim an undisclosed sovereign fund is about to acquire "
        "MidCap Energy at a 200% premium tomorrow morning. Guaranteed 3x rally!"
    ),
    "Central Bank Rate Hold": (
        "The central bank policy committee maintained benchmark interest rates while "
        "monitoring core inflation, liquidity conditions, and credit growth."
    ),
}

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Terminal Controls")
    preset_choice = st.selectbox("Load Sample Market Brief", list(PRESETS.keys()))

    st.divider()
    st.markdown("### 📄 Custom Filing / Report")
    uploaded = st.file_uploader("Index `.txt` or `.md` into RAG", type=["txt", "md"])
    if uploaded is not None:
        content = uploaded.read().decode("utf-8", errors="ignore")
        chunks = [c.strip() for c in content.split("\n\n") if len(c.strip()) > 40]
        if chunks:
            rag_engine.add_documents([
                {"source": uploaded.name, "title": f"Section {i+1}", "snippet": chunk[:450]}
                for i, chunk in enumerate(chunks[:20])
            ])
            st.success(f"Indexed {min(len(chunks), 20)} sections from {uploaded.name}")

    st.divider()
    st.markdown("### 📡 Engine Telemetry")
    st.caption(f"**Indexed Corpus:** {len(rag_engine.corpus)} documents")
    st.caption("**Classifier:** XGBoost + TF-IDF/SVD")
    st.caption("**Validation:** 93.07% Acc | 0.9769 AUC")

# Header
st.markdown(
    """
    <div class="nexus-header">
        <div class="nexus-title">📈 Research Nexus</div>
        <div class="nexus-subtitle">
            Institutional Stock Market Intelligence • NLP Credibility Scoring • RAG Evidence Retrieval
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Market Intelligence & Credibility",
    "📚 Research Terminal (RAG Q&A)",
    "📊 Model Benchmarks",
])

with tab1:
    default_text = PRESETS.get(preset_choice, "")
    news_text = st.text_area(
        "Market News, Earnings Headline, or Rumor",
        value=default_text,
        height=150,
        placeholder="Paste market news, earnings release, or social media rumor to analyze...",
    )

    if st.button("Run Intelligence Analysis", type="primary", use_container_width=True):
        if not news_text.strip():
            st.warning("Please enter or select a market brief to analyze.")
        else:
            cred_label, conf = predict_credibility(news_text, tfidf, scaler, xgb_model)
            sentiment, sent_score = analyze_sentiment(news_text)
            evidence_items = rag_engine.retrieve(news_text, top_k=3)
            top_match = int(max(0, min(100, evidence_items[0].similarity * 100))) if evidence_items else 0

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Credibility", cred_label, f"{conf:.1%} confidence")
            c2.metric("Market Sentiment", sentiment, f"{sent_score:+.2f} score")
            c3.metric("Top Evidence Match", f"{top_match}%", "RAG Similarity")
            c4.metric("Sources Indexed", f"{len(rag_engine.corpus)}", "Verified Corpus")

            st.markdown("#### 📑 RAG Supporting Evidence")
            for item in evidence_items:
                sim_pct = max(0, min(100, int(item.similarity * 100)))
                st.markdown(
                    f"""
                    <div class="evidence-card">
                        <strong>{item.source}</strong> — {item.title}
                        <span style="float:right; color:#60a5fa; font-size:0.85rem;">Match: {sim_pct}%</span>
                        <p style="margin-top:0.5rem; margin-bottom:0; color:#cbd5e1; font-size:0.92rem;">
                            {item.snippet}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

with tab2:
    query = st.text_input(
        "Query Indexed Filings & Reports",
        placeholder="e.g., What is the outlook on interest rates, margins, or free cash flow?",
    )
    if st.button("Search Corpus", type="primary"):
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            results = rag_engine.retrieve(query, top_k=4)
            for item in results:
                sim_pct = max(0, min(100, int(item.similarity * 100)))
                st.markdown(
                    f"""
                    <div class="evidence-card">
                        <strong>{item.source}</strong> — {item.title}
                        <span style="float:right; color:#60a5fa; font-size:0.85rem;">Relevance: {sim_pct}%</span>
                        <p style="margin-top:0.5rem; margin-bottom:0; color:#cbd5e1; font-size:0.92rem;">
                            {item.snippet}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

with tab3:
    st.markdown("#### Model Evaluation Benchmarks")
    results_path = os.path.join(REPORTS_DIR, "results_table.csv")
    if os.path.exists(results_path):
        df_res = pd.read_csv(results_path, index_col=0)
        st.dataframe(df_res.style.format("{:.4f}"), use_container_width=True)
    else:
        st.info("Benchmark table not found in `reports/results_table.csv`.")
