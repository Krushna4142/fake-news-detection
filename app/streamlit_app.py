import os
import io
import json
import time
import base64
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from src.utils import (
    load_or_train_default,
    normalize_labels,
    scrape_article_text,
    get_domain_credibility,
    ensure_nltk,
)
# Optional import to tolerate older cached utils
try:
    from src.utils import extract_text_from_pdf  # type: ignore
except Exception:
    def extract_text_from_pdf(_bytes: bytes) -> str:
        return ""
from src.preprocess import build_preprocessor
from src.features import get_feature_extractor
from src.models import get_classifier
from src.evaluate import evaluate_model, plot_confusion_matrix
from src.explain import get_lime_explainer, explain_instance_lime

st.set_page_config(page_title="Fake News Detector", layout="wide")

# Simple theme toggle via session_state CSS
if "theme" not in st.session_state:
    st.session_state.theme = "light"

with st.sidebar:
    st.title("📰 Fake News Detector")
    mode = st.radio("Theme", ["light", "dark"], index=0 if st.session_state.theme=="light" else 1, key="sidebar_theme")
    st.session_state.theme = mode
    st.markdown("---")

    st.header("Configuration")
    feature_choice = st.selectbox(
        "Feature Extraction",
        ["tfidf", "word2vec", "bert_embed"],
        index=0,
        key="sidebar_feature",
        help="Choose how to convert text into features. TF-IDF is fast; BERT yields stronger semantics (heavier).",
    )
    model_choice = st.selectbox(
        "Model",
        ["logreg", "rf", "svm"],
        index=0,
        key="sidebar_model",
        help="LogReg and SVM work well with TF-IDF; RF can capture non-linearities.",
    )
    tune_flag = st.checkbox("Tune hyperparameters", value=True, key="sidebar_tune")
    ensemble_flag = st.checkbox("Use ensemble (soft voting)", value=True, key="sidebar_ensemble")
    st.caption("Tip: Start with TF-IDF + Logistic Regression for speed.")

    st.markdown("---")
    st.header("Load/Train")
    if st.button("Load or Train Baseline", key="btn_load_train"):
        with st.spinner("Loading or training model..."):
            ensure_nltk()
            # Robust call: do not pass tune/ensemble to avoid signature mismatch
            artifacts = load_or_train_default(feature_choice, model_choice)
            st.session_state.artifacts = artifacts
        st.success("Ready!")

# Apply theme CSS
if st.session_state.theme == "dark":
    st.markdown(
        """
        <style>
        .stApp { background-color: #0e1117; color: #e5e5e5; }
        .stTextInput>div>div>input, .stTextArea textarea { background: #1b1f2a; color: #e5e5e5; }
        .stSelectbox [data-baseweb="select"]>div { background: #1b1f2a; }
        </style>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="header-bar fade-transition">
      <div class="header-title">Fake News Detection Platform</div>
      <div class="brand-right">Created by <strong>Krushna</strong>
        <img src="https://avatars.githubusercontent.com/u/9919?s=64" alt="logo"/>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Tabs
predict_tab, dashboard_tab, train_tab = st.tabs(["🔮 Predict", "📊 Dashboard", "🧪 Train/Evaluate"])

with predict_tab:
    st.subheader("Enter news text or URL, or upload a file")
    col1, col2 = st.columns(2)
    with col1:
        text_input = st.text_area("Paste article text", height=200, key="predict_text", help="Paste any news snippet or full article here.")
        url_input = st.text_input("...or paste a URL to scrape", key="predict_url", help="We will fetch the main content from the page.")
    with col2:
        uploaded = st.file_uploader(
            "Upload .txt, .csv or .pdf (columns: text,label optional)",
            type=["txt", "csv", "pdf"],
            key="predict_upload",
            help="Drop a .txt/.csv/.pdf file. We'll preview it below.",
        )
        if uploaded is not None:
            st.caption(f"Selected file: {uploaded.name}")
            if uploaded.name.lower().endswith(".pdf"):
                file_bytes = uploaded.read()
                pdf_text = extract_text_from_pdf(file_bytes)
                if pdf_text:
                    st.markdown("**File preview (.pdf):**")
                    st.code((pdf_text[:800] + ("..." if len(pdf_text)>800 else "")))
                    text_input = pdf_text
                else:
                    st.warning("Could not extract text from PDF (install PyPDF2 for best results).")
            elif uploaded.name.lower().endswith(".txt"):
                file_text = uploaded.read().decode("utf-8", errors="ignore")
                st.markdown("**File preview (.txt):**")
                st.code((file_text[:600] + ("..." if len(file_text)>600 else "")))
                text_input = file_text
            else:
                df = pd.read_csv(uploaded)
                st.markdown("**File preview (.csv):**")
                st.dataframe(df.head())

    # Decision threshold for FAKE class (label=1) and live prediction toggle
    threshold = st.slider("Decision threshold for FAKE (class=1)", 0.1, 0.9, 0.5, 0.05, key="predict_threshold", help="Lower makes it easier to flag Fake; higher requires stronger evidence.")
    live_mode = st.checkbox("Live prediction (updates as you type)", value=False, key="live_mode", help="Runs the model automatically when you change inputs.")

    def run_prediction(text: str):
        ensure_nltk()
        if "artifacts" not in st.session_state:
            st.warning("Load or train a baseline first from the sidebar.")
        else:
            artifacts = st.session_state.artifacts
            preproc = artifacts["preprocessor"]
            fe = artifacts["feature_extractor"]
            clf = artifacts["model"]

            with st.spinner("Analyzing..."):
                proc_text = preproc([text])
                X = fe.transform(proc_text)
                proba = clf.predict_proba(X)[0]
            # Map using adjustable threshold for FAKE class (1)
            fake_prob = float(proba[1]) if len(proba) > 1 else float(proba[0])
            pred = 1 if fake_prob >= threshold else 0
            label = artifacts["label_mapping_rev"].get(pred, str(pred))

            # Pretty result card
            colA, colB = st.columns([2,1])
            with colA:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                if pred == 1:
                    st.markdown(f"<span class='badge badge-error'>👎 FAKE • {fake_prob:.1%} confidence</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<span class='badge badge-success'>👍 REAL • {1-fake_prob:.1%} confidence</span>", unsafe_allow_html=True)
                st.progress(fake_prob)
                st.markdown('</div>', unsafe_allow_html=True)

            # Explanation method
            exp_method = st.selectbox("Explain prediction with", ["LIME", "SHAP (beta)"] , index=0, key="exp_method", help="LIME is fast; SHAP is experimental here.")
            with st.expander("Explanation", expanded=False):
                if exp_method == "LIME":
                    explainer = get_lime_explainer(class_names=list(artifacts["label_mapping_rev"].values()))
                    def predict_fn_text(texts):
                        pt = preproc(texts)
                        Xt = fe.transform(pt)
                        return clf.predict_proba(Xt)
                    exp_fig = explain_instance_lime(explainer, text, predict_fn_text)
                    st.pyplot(exp_fig)
                else:
                    st.info("SHAP is not enabled by default. For tree models/transformers it may be slow. We recommend LIME for quick insights.")

    # Trigger prediction via button or live mode
    if st.button("Predict", key="btn_predict"):
        text = text_input.strip()
        if not text and url_input:
            with st.spinner("Scraping URL..."):
                text = scrape_article_text(url_input) or ""
        if not text:
            st.error("No input text provided.")
        else:
            run_prediction(text)
    elif live_mode:
        text = text_input.strip()
        if text:
            run_prediction(text)

with dashboard_tab:
    st.subheader("Distributions and Word Clouds")

    # Load dataset if available
    data_path = "data/data.csv" if os.path.exists("data/data.csv") else "data/sample_data.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df = normalize_labels(df)
        st.write("Dataset:", data_path, df.shape)
        show_wc = st.checkbox("Show word clouds", value=True, key="dash_wc")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Class distribution")
            fig, ax = plt.subplots(figsize=(4,3))
            sns.countplot(x="label", data=df, ax=ax)
            st.pyplot(fig)
        with col2:
            st.write("Top words by class")
            if show_wc:
                preproc = build_preprocessor()
                texts_fake = " ".join(preproc(df[df["label"]==1]["text"].astype(str).tolist()))
                texts_real = " ".join(preproc(df[df["label"]==0]["text"].astype(str).tolist()))
                fig2, ax2 = plt.subplots(1,2, figsize=(10,3))
                wc_fake = WordCloud(width=400, height=300, background_color="white").generate(texts_fake or "fake")
                wc_real = WordCloud(width=400, height=300, background_color="white").generate(texts_real or "real")
                ax2[0].imshow(wc_fake); ax2[0].axis('off'); ax2[0].set_title('Fake')
                ax2[1].imshow(wc_real); ax2[1].axis('off'); ax2[1].set_title('Real')
                st.pyplot(fig2)
    else:
        st.info("No dataset found. Add data/data.csv")

with train_tab:
    st.subheader("Quick Train/Evaluate")
    data_path = st.text_input("Path to CSV dataset (text,label)", value="data/sample_data.csv", key="train_data_path")
    test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05, key="train_test_size")
    feature_sel = st.selectbox("Features", ["tfidf", "word2vec", "bert_embed"], index=0, key="train_feature")
    model_sel = st.selectbox("Model", ["logreg", "rf", "svm"], index=0, key="train_model")
    tune_train = st.checkbox("Tune hyperparameters", value=True, key="train_tune")
    ensemble_train = st.checkbox("Use ensemble (soft voting)", value=True, key="train_ensemble")

    if st.button("Run Training", key="btn_run_train"):
        ensure_nltk()
        with st.spinner("Training..."):
            from src.train import train_pipeline
            artifacts, metrics, cm = train_pipeline(
                data_path=data_path,
                features=feature_sel,
                model_name=model_sel,
                test_size=float(test_size),
                tune=bool(tune_train),
                ensemble=bool(ensemble_train),
            )
            st.session_state.artifacts = artifacts
        st.success("Training complete!")
        # KPI metrics
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        k2.metric("Precision", f"{metrics['precision']:.3f}")
        k3.metric("Recall", f"{metrics['recall']:.3f}")
        k4.metric("F1-score", f"{metrics['f1']:.3f}")
        fig = plot_confusion_matrix(cm, class_names=list(artifacts["label_mapping_rev"].values()))
        st.pyplot(fig)

st.caption("API available at /docs when running uvicorn api.main:app. © 2025")

