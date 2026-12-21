"""
Financial RAG & Sentiment Engine for Research Nexus.

1. Indexes trusted financial filings/announcements (and user-uploaded reports)
   using dense sentence embeddings (with TF-IDF cosine-similarity fallback).
2. Retrieves cited evidence for stock research Q&A and market rumor verification.
3. Computes lexical financial sentiment (Bullish / Bearish / Neutral).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import pandas as pd


@dataclass
class EvidenceItem:
    source: str
    title: str
    snippet: str
    similarity: float


FINANCIAL_CORPUS: List[dict] = [
    {
        "source": "SEC 10-K / Earnings",
        "title": "Quarterly Revenue & Operating Margin Guidance",
        "snippet": "Reported year-over-year revenue growth driven by cloud and enterprise demand, with operating margins expanding 140 bps.",
    },
    {
        "source": "RBI / Federal Reserve",
        "title": "Monetary Policy & Interest Rate Outlook",
        "snippet": "Central bank policy committee maintained benchmark rates while monitoring core inflation and liquidity conditions.",
    },
    {
        "source": "SEBI / Exchange Filing",
        "title": "Corporate Action, Dividend & Buyback Disclosure",
        "snippet": "Board of directors approved interim dividend distribution and disclosed capital expenditure plans for the upcoming fiscal year.",
    },
    {
        "source": "Institutional Research",
        "title": "Debt-to-Equity & Free Cash Flow Analysis",
        "snippet": "Strong free cash flow generation reduced net debt-to-equity ratio, improving balance sheet resilience against rate volatility.",
    },
    {
        "source": "Market Surveillance",
        "title": "Unverified Merger & Rumor Clarification",
        "snippet": "Company issued an official exchange clarification denying speculative media reports regarding unannounced acquisition talks.",
    },
]

BULLISH_WORDS = {
    "growth", "surge", "beat", "profit", "expansion", "upgrade", "buyback",
    "dividend", "rally", "outperform", "strong", "record", "gain", "bullish",
}
BEARISH_WORDS = {
    "loss", "decline", "miss", "downgrade", "debt", "lawsuit", "fraud",
    "drop", "slump", "bearish", "risk", "warning", "cut", "default",
}


def analyze_sentiment(text: str) -> Tuple[str, float]:
    """Return (sentiment_label, score in [-1, 1]) for financial text."""
    tokens = {w.strip(".,!?;:\"'()[]{}").lower() for w in text.split()}
    pos = len(tokens & BULLISH_WORDS)
    neg = len(tokens & BEARISH_WORDS)
    total = pos + neg
    if total == 0:
        return "Neutral", 0.0
    score = (pos - neg) / total
    if score > 0.15:
        return "Bullish", score
    if score < -0.15:
        return "Bearish", score
    return "Neutral", score


def load_financial_corpus(max_dataset_docs: int = 1500) -> List[dict]:
    """Load curated financial filings + verified REAL market/news documents (200+ docs)."""
    docs = list(FINANCIAL_CORPUS)
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(root_dir, "data", "raw", "fake_or_real_news.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        real_df = df[df["label"].astype(str).str.upper() == "REAL"].dropna(subset=["title", "text"])
        # Prioritize business, economy, market, bank, rate, trade, corporate articles
        keywords = r"market|stock|economy|bank|rate|fed|inflation|trade|company|billion|million|tax|oil|energy"
        fin_df = real_df[real_df["text"].str.contains(keywords, case=False, na=False)].head(max_dataset_docs)
        if len(fin_df) < max_dataset_docs:
            fin_df = real_df.head(max_dataset_docs)
        for _, row in fin_df.iterrows():
            docs.append({
                "source": "Verified News Archive",
                "title": str(row["title"]).strip(),
                "snippet": str(row["text"]).strip()[:350] + "...",
            })
    return docs


class FinancialRAG:
    """Embedding-based retrieval layer for stock research & rumor verification."""

    def __init__(self, corpus: List[dict] | None = None, model_name: str = "all-MiniLM-L6-v2"):
        self.corpus = list(corpus) if corpus else load_financial_corpus()
        self.model_name = model_name
        self._embedder = None
        self._tfidf = None
        self._corpus_embeddings = None
        self._build_index()

    def add_documents(self, docs: List[dict]) -> None:
        """Add custom company filings or reports and rebuild the index."""
        self.corpus.extend(docs)
        self._build_index()

    def _build_index(self) -> None:
        texts = [f"{doc['title']}. {doc['snippet']}" for doc in self.corpus]
        try:
            from sentence_transformers import SentenceTransformer

            if self._embedder is None:
                self._embedder = SentenceTransformer(self.model_name)
            self._corpus_embeddings = self._embedder.encode(texts, normalize_embeddings=True)
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(stop_words="english")
            self._corpus_embeddings = self._tfidf.fit_transform(texts).toarray()
            norms = np.linalg.norm(self._corpus_embeddings, axis=1, keepdims=True) + 1e-10
            self._corpus_embeddings = self._corpus_embeddings / norms

    def _encode_query(self, query: str) -> np.ndarray:
        if self._embedder is not None:
            return self._embedder.encode([query], normalize_embeddings=True)[0]
        vec = self._tfidf.transform([query]).toarray()[0]
        norm = np.linalg.norm(vec) + 1e-10
        return vec / norm

    def retrieve(self, query: str, top_k: int = 3) -> List[EvidenceItem]:
        """Retrieve top-k matching evidence items from the financial corpus."""
        if not query.strip():
            return []
        q_emb = self._encode_query(query)
        scores = np.dot(self._corpus_embeddings, q_emb)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            EvidenceItem(
                source=self.corpus[idx]["source"],
                title=self.corpus[idx]["title"],
                snippet=self.corpus[idx]["snippet"],
                similarity=float(scores[idx]),
            )
            for idx in top_indices
        ]
