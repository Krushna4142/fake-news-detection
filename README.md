<div align="center">
  <br />
  <h1>📰 Fake News Detection Platform</h1>
  <p>Production-style Fake/Real news classifier with a modern Streamlit UI, Explainable AI (LIME), and an optional FastAPI endpoint.</p>
  <br />
  <div>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
    <img src="https://img.shields.io/badge/Streamlit-%F0%9F%93%88-red?logo=streamlit&logoColor=white" />
    <img src="https://img.shields.io/badge/Transformers-HF-ff9c00?logo=huggingface&logoColor=white" />
    <img src="https://img.shields.io/badge/Scikit--learn-ML-0a7"> 
    <img src="https://img.shields.io/badge/Made%20with-%E2%9D%A4%EF%B8%8F-blueviolet" />
  </div>
</div>

## 📋 Table of Contents

1. 🤖 [Introduction](#-introduction)
2. ⚙️ [Tech Stack](#%EF%B8%8F-tech-stack)
3. 🔋 [Features](#-features)
4. 🤸 [Quick Start](#-quick-start)
5. 🧠 [Training & Evaluation](#-training--evaluation)
6. 🧩 [Explainability](#-explainability)
7. 🗂️ [Project Structure](#%EF%B8%8F-project-structure)
8. 🧾 [Dataset](#-dataset)
9. 🔌 [API](#-api)
10. 🖼️ [Screenshots](#%EF%B8%8F-screenshots)
11. 🚀 [Deployment](#-deployment)

## 🤖 Introduction

This platform detects whether a news article is Fake or Real. It supports multiple feature extractors (TF‑IDF, Word2Vec, BERT sentence embeddings) and models (LogReg, RF, SVM), provides a polished UI with dark/light themes, and offers explainability with LIME. A FastAPI endpoint is included for integrations.

## ⚙️ Tech Stack

- Python, Scikit‑learn, NLTK, Gensim, Sentence‑Transformers (optional)
- Streamlit (frontend), FastAPI (API)
- Matplotlib/Seaborn, WordCloud

## 🔋 Features

- Classification models: Logistic Regression, Random Forest, SVM
- Feature extractors: TF‑IDF, Word2Vec, BERT sentence embeddings (all‑MiniLM‑L6‑v2)
- Preprocessing: punctuation removal, stopwords, lemmatization, stemming
- UI: modern dark/light theme, card layout, tooltips, live prediction, file upload (txt/csv/pdf), URL scraping
- Results: color‑coded verdicts (Real/✅, Fake/❌), confidence progress bar, LIME explanations
- Dashboard: class distribution, word clouds
- Train/Evaluate: tuned models + optional soft‑voting ensemble, metrics (Accuracy/Precision/Recall/F1) and confusion matrix
- API: `/predict` returns labels and probabilities

## 🤸 Quick Start

```bash
# 1) Create a venv (Windows)
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip

# 2) Install dependencies (lightweight set)
.\.venv\Scripts\python -m pip install -r requirements-lite.txt
.\.venv\Scripts\python -m nltk.downloader punkt stopwords wordnet omw-1.4

# 3) Run the Streamlit app
.\.venv\Scripts\python -m streamlit run app\streamlit_app.py
```

## 🧠 Training & Evaluation

Train a tuned model and optional soft‑voting ensemble:

```bash
.\.venv\Scripts\python -m src.train --data_path data\data.csv --features tfidf --model logreg --tune --ensemble
```

Artifacts are saved to `models/` and used by the app.

## 🧩 Explainability

The app uses LIME to highlight words influencing the decision toward Fake/Real. SHAP can be added for some models but is heavier.

## 🗂️ Project Structure

```
fake-news-detection/
├─ app/
│  └─ streamlit_app.py
{{ ... }}
├─ models/
│  └─ .gitkeep
├─ notebooks/
│  └─ README.md
├─ requirements.txt
├─ requirements-lite.txt
├─ .streamlit/config.toml
└─ README.md
```

## 🧾 Dataset

Use any labeled dataset with columns `text` and `label` (0/1 or REAL/FAKE).

Good sources:
- Fake and Real News Dataset: https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset
- LIAR Dataset: https://www.kaggle.com/rtatman/deception-detection

Place your file at `data/data.csv`.

## 🔌 API

Start the API:

```bash
.\.venv\Scripts\python -m uvicorn api.main:app --reload --port 8000
```

Interactive docs: http://127.0.0.1:8000/docs

## 🖼️ Screenshots

Place your images in `docs/screenshots/` and they will render on GitHub. The three below are wired up:

<p align="center">
  <img src="docs/screenshots/predict_screen.png" alt="Predict screen" width="900" />
  <br />
  <em>Predict tab — paste text/URL, upload file, threshold and live prediction.</em>
</p>

<p align="center">
  <img src="docs/screenshots/dashboard_screen.png" alt="Dashboard screen" width="900" />
  <br />
  <em>Dashboard — class distribution and word clouds.</em>
</p>

<p align="center">
  <img src="docs/screenshots/prediction_with_explanation.png" alt="Prediction with LIME explanation" width="900" />
  <br />
  <em>Prediction result with confidence bar and LIME explanation.</em>
</p>

## 🚀 Deployment

- Streamlit Cloud / Hugging Face Spaces: set the entrypoint to `app/streamlit_app.py`.
- Push model artifacts to the repo or generate them at startup.

---

Made with ❤️ using Python, Scikit‑learn, Streamlit, and LIME.
