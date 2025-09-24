import os
import re
import json
import joblib
import socket
import pandas as pd
from urllib.parse import urlparse

from .config import MODELS_DIR, DATA_DIR


def ensure_nltk():
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    for pkg in ['stopwords', 'wordnet', 'omw-1.4']:
        try:
            nltk.data.find(f'corpora/{pkg}')
        except LookupError:
            nltk.download(pkg)


def load_or_train_default(features: str = 'tfidf', model_name: str = 'logreg', tune: bool = False, ensemble: bool = False):
    """Load latest artifacts if present; otherwise train on sample data."""
    artifacts = load_latest_artifacts()
    if artifacts:
        return artifacts
    # Fallback: train on sample_data
    sample = os.path.join(DATA_DIR, 'sample_data.csv')
    from .train import train_pipeline
    artifacts, _metrics, _cm = train_pipeline(sample, features, model_name, tune=tune, ensemble=ensemble)
    return artifacts


def load_latest_artifacts():
    model_path = os.path.join(MODELS_DIR, 'model.pkl')
    fe_path = os.path.join(MODELS_DIR, 'features.pkl')
    preproc_path = os.path.join(MODELS_DIR, 'preprocessor.pkl')
    label_map_path = os.path.join(MODELS_DIR, 'label_mapping.json')
    if all(os.path.exists(p) for p in [model_path, fe_path, preproc_path, label_map_path]):
        artifacts = {
            'model': joblib.load(model_path),
            'feature_extractor': joblib.load(fe_path),
            'preprocessor': joblib.load(preproc_path),
            'label_mapping': json.load(open(label_map_path)),
        }
        artifacts['label_mapping_rev'] = {int(v): k for k, v in artifacts['label_mapping'].items()}
        return artifacts
    return None


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'label' not in df.columns:
        raise ValueError('Dataset must include a label column')
    mapping = {"FAKE": 1, "fake": 1, "Fake": 1, "FALSE": 1, "false": 1, "False": 1,
               "REAL": 0, "real": 0, "Real": 0, "TRUE": 0, "true": 0, "True": 0}
    df['label'] = df['label'].apply(lambda x: mapping.get(x, int(x)))
    return df


def scrape_article_text(url: str) -> str:
    text = ''
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded) or ''
            if text:
                return text
    except Exception:
        pass
    try:
        from newspaper import Article
        article = Article(url)
        article.download(); article.parse()
        return article.text
    except Exception:
        return ''


TRUSTED_DOMAINS = {
    'bbc.com': 0.9,
    'nytimes.com': 0.88,
    'theguardian.com': 0.87,
    'reuters.com': 0.92,
}

def get_domain_credibility(url: str) -> float:
    try:
        netloc = urlparse(url).netloc
        # strip subdomains
        parts = netloc.split('.')
        domain = '.'.join(parts[-2:]) if len(parts) >= 2 else netloc
        return TRUSTED_DOMAINS.get(domain, 0.5)
    except Exception:
        return 0.5


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file (bytes). Requires PyPDF2. Returns empty string on failure."""
    try:
        import io
        from PyPDF2 import PdfReader
        with io.BytesIO(file_bytes) as bio:
            reader = PdfReader(bio)
            texts = []
            for page in reader.pages:
                try:
                    texts.append(page.extract_text() or "")
                except Exception:
                    continue
            return "\n".join(texts).strip()
    except ImportError:
        # PyPDF2 not installed
        return ""
    except Exception:
        return ""
