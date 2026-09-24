# 📰 Fake News Detection: TabPFN vs Traditional ML

A practical machine learning classification project that benchmarks Logistic Regression, Random Forest, XGBoost, and TabPFN on the task of detecting fake news articles, using a consistent, leakage-safe evaluation pipeline.

The project focuses not only on predictive performance, but also on model interpretability, error analysis, reproducibility, and deployment.

## 🚀 Project Overview

The goal of this project is to answer a simple question:

> Can a modern foundation model for tabular data outperform strong traditional machine learning baselines when text is turned into structured features?

News text is converted into a tabular representation (TF-IDF + engineered linguistic/stylistic features), and four models are trained and evaluated under the same experimental setup:

- **Logistic Regression** — linear baseline
- **Random Forest** — tree-based ensemble baseline
- **XGBoost** — gradient-boosted tree model
- **TabPFN** — pretrained transformer-based model for tabular classification

The final system provides a complete ML workflow from data preprocessing → feature engineering → model training → evaluation → explainability → error analysis → API deployment → interactive demo.

## 🎯 Problem Statement

This project solves a supervised **binary classification** problem: predict whether a news article is **FAKE** or **REAL** from its title and body text.

Key objectives:

- Build a reliable, leakage-safe text classification pipeline.
- Establish strong baseline models on text-derived tabular features.
- Experiment with TabPFN on high-dimensional text features (via dimensionality reduction).
- Compare models using consistent evaluation metrics.
- Analyze which words and stylistic signals drive fake-vs-real predictions.
- Deploy the best-performing model as an API and interactive demo.

## 📊 Dataset

**Dataset:** [Fake and Real News Dataset](https://github.com/joolsa/fake_real_news_dataset) (G. McIntire, "Fake or Real News")

The dataset contains **6,335 news articles** (before cleaning), each with a `title`, `text`, and `label`. After removing 275 duplicate articles, **6,060 articles** remain.

### Target Variable

`label` → encoded as `target`:

- `0` → **FAKE** (3,071 articles, 50.7%)
- `1` → **REAL** (2,989 articles, 49.3%)

The classes are naturally near-balanced, so no resampling was required — stratified splitting was used to preserve this balance across train/val/test.

### Feature Types

Two feature families are combined:

- **Text features (TF-IDF):** up to 3,000 unigram + bigram TF-IDF features, fit only on the training set (`stop_words="english"`).
- **Engineered linguistic/stylistic features:** `char_count`, `word_count`, `avg_word_len`, `exclaim_count`, `question_count`, `upper_word_count`, `upper_ratio`, `digit_count`, `punct_count` — computed from the **raw** (uncleaned) text so that stylistic signals like ALL-CAPS words and excessive punctuation survive.

For TabPFN specifically, the 3,000-dim TF-IDF matrix is reduced to 100 dimensions via `TruncatedSVD` (TabPFN expects a compact dense input), combined with the 9 linguistic features → 109-dim input.

### Data Preparation

The preprocessing pipeline (`src/preprocessing.py`) includes:

- Missing-value handling and duplicate removal
- Text cleaning (lowercasing, URL/email removal, punctuation/digit stripping) for TF-IDF
- Separate extraction of stylistic features from raw text (before cleaning)
- Stratified train (70%) / validation (10%) / test (20%) split
- Class-distribution analysis
- All TF-IDF/SVD/scaler transformers are **fit only on the training split** to prevent leakage

## 🧠 Models

Four models are evaluated using the same train/test split and the same underlying features.

### 1. Logistic Regression
Fast, interpretable linear baseline trained on the full TF-IDF + linguistic feature set.

### 2. Random Forest
Bagging ensemble (300 trees) on the same sparse feature set — provides non-linear decision boundaries and built-in feature importance.

### 3. XGBoost
Gradient-boosted trees (400 estimators, depth 6, learning rate 0.08) — the top performer in this benchmark.

### 4. TabPFN
Pretrained transformer-based tabular classifier, trained on the 109-dim dense (SVD + linguistic) representation.

> **Note on this run:** TabPFN downloads its pretrained weights from a gated HuggingFace repository on first use. This benchmark was executed in a sandboxed environment without HuggingFace access, so the TabPFN row below is **not available for this run** — the full training code (`src/train.py`) is included and will train TabPFN automatically once run in an environment with HuggingFace access (`huggingface.co/Prior-Labs/tabpfn_3`, requires accepting the license + `hf auth login`).

## 🧪 Experimental Setup

To make the comparison fair, all models use:

- The same dataset and target variable
- The same stratified train/test split (`random_state=42`)
- The same evaluation metrics
- No information from the test set during training or feature-transformer fitting

The test set (1,212 articles) is treated as a final holdout and evaluated only after model development.

## 📈 Evaluation Metrics

Models are compared using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.

## 🏆 Results

Evaluated on the held-out test set (1,212 articles: 614 FAKE, 598 REAL):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 89.85% | 93.26% | 85.62% | 89.28% | 0.9605 |
| Random Forest | 89.93% | 91.03% | 88.29% | 89.64% | 0.9635 |
| **XGBoost** | **93.07%** | **94.16%** | **91.64%** | **92.88%** | **0.9769** |
| TabPFN | *not run — see note above* | | | | |

![Model Comparison](reports/figures/model_comparison.png)

![Confusion Matrices](reports/figures/confusion_matrices.png)

### Key Findings

- **XGBoost** achieved the highest overall performance across every metric, improving ~3 points of accuracy and ~4 points of F1 over both baselines.
- **Random Forest** slightly outperformed Logistic Regression on Recall and F1, suggesting some non-linear structure in the TF-IDF + stylistic feature space.
- **Logistic Regression** had the highest Precision among the traditional baselines, making it a reasonable "low false-alarm" choice despite lower Recall.
- **TabPFN** could not be benchmarked in this sandboxed run (see note above); the code path is fully implemented and ready to run wherever HuggingFace weights are reachable.

## 🔍 Explainability

### SHAP Analysis (on XGBoost, the best model)

![SHAP Summary](reports/figures/shap_summary.png)

Top global predictors by mean |SHAP value| combine **content words** and **stylistic signals**:

| Rank | Feature | Type |
|---|---|---|
| 1 | `said` | content word |
| 2 | `october` | content word (temporal) |
| 3 | `punct_count` | **stylistic feature** |
| 4 | `upper_ratio` | **stylistic feature** |
| 5 | `republican` | content word |
| 6 | `exclaim_count` | **stylistic feature** |

This is a genuinely interesting finding: **engineered stylistic features rank among the top 5 global predictors**, alongside politically-loaded content words — i.e. *how* an article is written (punctuation density, capitalization) carries real predictive signal, not just *what* it's about.

### Individual Prediction Explanation

For one sampled article ("Donald Trump doesn't want to make America great...", true label REAL, predicted P(REAL) = 0.99), the top contributing features were `said` (+0.83), `obama` (+0.64), `punct_count` (+0.49), and `upper_ratio` (+0.37) — all pushing toward REAL, consistent with the measured, low-punctuation style typical of the REAL articles in this dataset.

Full outputs: `reports/top_shap_features.csv`, `reports/individual_explanation_sample0.csv`, `reports/figures/shap_bar.png`.

## 🔬 Error Analysis

On the 1,212-article test set, XGBoost made **84 errors** (34 false positives, 50 false negatives):

- **Class-specific accuracy:** FAKE 94.46% (580/614) vs REAL 91.64% (548/598) — the model is slightly better at catching fake articles than confirming real ones.
- **Confidence calibration:** correct predictions have a much higher average confidence (0.944) than incorrect ones (0.765) — the model tends to be "less sure" exactly when it's wrong, a good calibration signal.
- **Most confident mistakes** included a REAL article titled *"Facebook is full of fake news stories. On Election Day, don't fall for them."* — misclassified as FAKE, likely because discussing "fake news" pulls in vocabulary the model associates with the FAKE class. A genuinely interesting, ironic failure mode.

Full misclassified sample list: `reports/misclassified_samples.csv`.

## ⚡ Deployment Architecture

The best-performing model (XGBoost) is exposed through a REST API using FastAPI, with a Gradio front-end for interactive use.

```
                 ┌──────────────────┐
                 │     User Input   │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │   Gradio Demo    │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │    FastAPI       │
                 │   REST Endpoint  │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ Preprocessing +  │
                 │ Feature Pipeline │
                 │ (TF-IDF + ling.) │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ XGBoost Model    │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ Prediction +     │
                 │ Probability      │
                 └──────────────────┘
```

## 🐳 Docker

```bash
docker build -t fakenews-classifier .
docker run -p 8000:8000 fakenews-classifier
```

API accessible at `http://localhost:8000`.

## 🔌 FastAPI

```
POST /predict
```

Request:

```json
{
  "title": "Local council approves new budget",
  "text": "The city council voted 5-2 on Tuesday to approve a new infrastructure budget after months of public consultation, according to officials."
}
```

Response:

```json
{
  "prediction": "REAL",
  "probability_real": 0.78,
  "probability_fake": 0.22
}
```

## 🎨 Gradio Demo

An interactive Gradio interface lets users paste a headline + article body and get:

- Predicted label (FAKE / REAL)
- Confidence score
- Class probability breakdown

Includes two built-in examples: a neutral local-news snippet and a clickbait-style ALL-CAPS/exclamation-heavy snippet, to illustrate the effect of stylistic features on the prediction.

## 📁 Project Structure

```
fakenews-detection/
│
├── data/
│   ├── raw/                    # original fake_or_real_news.csv
│   └── processed/              # cleaned train/val/test splits
│
├── src/
│   ├── preprocessing.py        # cleaning, feature engineering, splitting
│   ├── train.py                # trains LR, RF, XGBoost, TabPFN
│   ├── evaluate.py             # test-set metrics + confusion matrices
│   └── error_analysis.py       # false positives/negatives, confidence analysis
│   └── explain.py              # SHAP global + individual explanations
│
├── api/
│   └── main.py                 # FastAPI /predict endpoint
│
├── app/
│   └── gradio_app.py           # Gradio interactive demo
│
├── models/                     # saved model + transformer artifacts (.joblib)
│
├── reports/
│   ├── figures/                # SHAP plots, confusion matrices, comparison chart
│   ├── results_table.csv
│   ├── confusion_matrices.json
│   ├── top_shap_features.csv
│   ├── individual_explanation_sample0.csv
│   └── misclassified_samples.csv
│
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## ⚙️ Installation

```bash
git clone <YOUR_GITHUB_REPOSITORY>
cd fakenews-detection

python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## ▶️ Running the Project

```bash
# 1. Preprocess raw data into train/val/test splits
python src/preprocessing.py

# 2. Train all models (LR, RF, XGBoost, TabPFN)
python src/train.py

# 3. Evaluate on the held-out test set
PYTHONPATH=src python src/evaluate.py

# 4. Run error analysis
PYTHONPATH=src python src/error_analysis.py

# 5. Generate SHAP explanations
PYTHONPATH=src python src/explain.py

# 6. Start the FastAPI server
uvicorn api.main:app --reload

# 7. Launch the Gradio demo
python app/gradio_app.py
```

## 🔐 Reproducibility

- Fixed random seed (`random_state=42`) used throughout (splitting, models, SHAP sampling).
- Train/val/test splits kept stratified and consistent across all scripts.
- All feature transformers (`TfidfVectorizer`, `TruncatedSVD`, `StandardScaler`) fit **only** on the training split.
- Test data isolated from all model development and feature-fitting steps.
- Model + transformer artifacts versioned via `.joblib` files in `models/`.

## 🛠️ Tech Stack

**Programming:** Python
**Machine Learning:** Scikit-learn, XGBoost, TabPFN
**NLP:** TF-IDF (scikit-learn), TruncatedSVD
**Data Processing:** Pandas, NumPy, SciPy (sparse matrices)
**Visualization & Explainability:** Matplotlib, Seaborn, SHAP
**Deployment:** FastAPI, Gradio, Docker
**Development:** Git, GitHub

## 📌 What I Learned

- Turning free text into a leakage-safe tabular representation (TF-IDF + engineered stylistic features) for benchmarking against tabular foundation models like TabPFN.
- Comparing fundamentally different model families on the same feature space.
- Evaluating classification models beyond accuracy (Precision/Recall trade-offs, ROC-AUC, calibration).
- Model explainability with SHAP on sparse/high-dimensional text-derived features.
- Structured error analysis (confidence calibration, class-specific accuracy).
- REST API development with FastAPI and interactive demos with Gradio.
- Docker-based deployment for reproducibility.
- Working around real-world constraints (e.g., gated model weights, sandboxed/offline environments) while keeping the pipeline fully reproducible elsewhere.

## 🚧 Limitations

- TabPFN could not be benchmarked in this particular run due to sandboxed-environment restrictions on downloading its gated pretrained weights — the code is ready and documented to run elsewhere.
- TF-IDF + SVD is a reasonable but lossy way to make text "tabular"; a transformer/embedding-based representation (e.g., Sentence-BERT) could better preserve semantic meaning.
- The dataset is US-politics-heavy circa 2016; performance may not generalize to other domains, languages, or more recent misinformation styles.
- A single train/test split may not fully represent model stability — cross-validation would give tighter estimates.
- SHAP explanations on ~3,000+ TF-IDF features are computationally expensive; explanations here were computed on a 300-article sample.

## 🔮 Future Improvements

- Run TabPFN end-to-end in an environment with HuggingFace access and add it to the comparison table.
- Cross-validation across multiple random seeds for tighter performance estimates.
- Replace TF-IDF+SVD with Sentence-BERT embeddings and re-run the full benchmark.
- Hyperparameter optimization (Optuna) for XGBoost and Random Forest.
- Calibration analysis and threshold optimization for the deployed model.
- Model monitoring, CI/CD pipeline, and automated retraining.
- Experiment tracking with MLflow.
- Cloud deployment (e.g., AWS/GCP) and data/concept drift detection for evolving misinformation styles.

## 📜 License

This project is licensed under the MIT License.

## 👨‍💻 Author

ADITYA YADAV

⭐ If you found this project useful, consider giving the repository a star.
