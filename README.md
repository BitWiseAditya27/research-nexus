# Research Nexus – AI Stock Market Research & Verification

An end-to-end NLP and Retrieval-Augmented Generation (RAG) platform for **stock market research, financial sentiment analysis, and market rumor verification**.

## Key Capabilities
1. **Market News & Rumor Verification**: Classifies market-moving news as **VERIFIED / CREDIBLE** or **UNVERIFIED / SPECULATIVE** using **XGBoost + TF-IDF/SVD** (**93.07% accuracy**, **92.88% F1-score**, **0.9769 ROC-AUC**).
2. **Stock Research Assistant (RAG Q&A)**: Indexes trusted financial filings (SEC/SEBI, RBI/Fed, earnings releases) and user-uploaded company reports using `sentence-transformers` embeddings to retrieve cited evidence.
3. **Financial Sentiment Dashboard**: Scores market text as **Bullish**, **Bearish**, or **Neutral** alongside credibility and RAG evidence in **Streamlit**.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
