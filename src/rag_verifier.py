"""
RAG Verification Layer for Research Nexus.

Matches input news claims against an indexed corpus of trusted sources using
dense sentence embeddings (with TF-IDF cosine-similarity fallback) to retrieve
supporting or refuting evidence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd


@dataclass
class EvidenceItem:
    source: str
    title: str
    snippet: str
    similarity: float


TRUSTED_CORPUS: List[dict] = [
    {
        "source": "Reuters",
        "title": "Global Economic Outlook and Central Bank Policy",
        "snippet": "Central banks across major economies signaled a data-dependent approach to interest rate adjustments amid moderating inflation.",
    },
    {
        "source": "Associated Press",
        "title": "Public Health Agencies Update Seasonal Vaccination Guidance",
        "snippet": "Health officials released updated annual immunization recommendations based on peer-reviewed clinical surveillance data.",
    },
    {
        "source": "BBC News",
        "title": "Renewable Energy Capacity Reaches Record High",
        "snippet": "Solar and wind installations accounted for the majority of new global power generation capacity added over the past year.",
    },
    {
        "source": "Nature",
        "title": "Advances in Machine Learning for Scientific Verification",
        "snippet": "Researchers demonstrated that combining lexical features with dense retrieval improves automated fact-checking accuracy.",
    },
    {
        "source": "World Health Organization",
        "title": "WHO Fact Sheet on Misinformation and Public Health",
        "snippet": "Verified public health guidance relies on transparent epidemiological evidence and multi-center clinical trials.",
    },
]


def load_trusted_corpus(csv_path: str | None = None, max_docs: int = 1000) -> List[dict]:
    """Load verified REAL news articles from the dataset as the RAG corpus."""
    if csv_path is None:
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(root_dir, "data", "raw", "fake_or_real_news.csv")

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        real_df = df[df["label"].astype(str).str.upper() == "REAL"].dropna(subset=["title", "text"])
        if max_docs:
            real_df = real_df.head(max_docs)
        return [
            {
                "source": "Verified Dataset (REAL)",
                "title": str(row["title"]).strip(),
                "snippet": str(row["text"]).strip()[:350] + "...",
            }
            for _, row in real_df.iterrows()
        ]
    return TRUSTED_CORPUS


class RAGVerifier:
    """Embedding-based retrieval layer for claim verification."""

    def __init__(self, corpus: List[dict] | None = None, model_name: str = "all-MiniLM-L6-v2"):
        self.corpus = corpus or load_trusted_corpus()
        self.model_name = model_name
        self._embedder = None
        self._tfidf = None
        self._corpus_embeddings = None
        self._build_index()

    def _build_index(self) -> None:
        texts = [f"{doc['title']}. {doc['snippet']}" for doc in self.corpus]
        try:
            from sentence_transformers import SentenceTransformer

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

    def retrieve(self, claim: str, top_k: int = 3) -> List[EvidenceItem]:
        """Retrieve top-k matching evidence items from the trusted corpus."""
        if not claim.strip():
            return []
        q_emb = self._encode_query(claim)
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
