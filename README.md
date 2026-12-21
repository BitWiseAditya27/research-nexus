# Research Nexus – RAG-Based Fake News Detection

An end-to-end NLP and Retrieval-Augmented Generation (RAG) application to classify **6,060 news articles** as **FAKE** or **REAL**, paired with an embedding-based evidence verification layer.

## Key Highlights
- **Classification Performance**: Achieved **93.07% accuracy**, **92.88% F1-score**, and **0.9769 ROC-AUC** using **XGBoost** with TF-IDF + TruncatedSVD features.
- **RAG Verification Layer**: Uses dense sentence embeddings (`sentence-transformers`) to match claims against an indexed corpus of trusted sources and retrieve supporting evidence.
- **Interactive UI**: Built with **Streamlit** (`app/streamlit_app.py`) alongside FastAPI (`api/main.py`).

## Model Evaluation Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 89.85% | 93.26% | 85.62% | 89.28% | 0.9605 |
| Random Forest | 89.93% | 91.03% | 88.29% | 89.64% | 0.9635 |
| **XGBoost** | **93.07%** | **94.16%** | **91.64%** | **92.88%** | **0.9769** |

## Project Structure

```text
research-nexus/
├── api/
│   └── main.py              # FastAPI inference service
├── app/
│   ├── streamlit_app.py     # Streamlit UI with RAG verification
│   └── gradio_app.py        # Legacy Gradio interface
├── models/                  # Trained TF-IDF, SVD, Scaler, and ML models
├── reports/                 # Evaluation metrics, SHAP features, confusion matrices
├── src/
│   ├── preprocessing.py     # Text cleaning & feature engineering
│   ├── train.py             # Model training pipeline
│   ├── evaluate.py          # Model evaluation & metrics
│   ├── explain.py           # SHAP explainability
│   ├── error_analysis.py    # Misclassification analysis
│   └── rag_verifier.py      # Embedding-based RAG evidence retriever
├── Dockerfile
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
