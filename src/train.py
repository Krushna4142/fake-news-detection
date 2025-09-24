import os
import json
import joblib
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

from .config import MODELS_DIR
from .utils import normalize_labels
from .preprocess import build_preprocessor
from .features import get_feature_extractor
from .models import get_classifier, get_param_distributions, build_soft_voting
from .evaluate import evaluate_model


def train_pipeline(data_path: str, features: str = 'tfidf', model_name: str = 'logreg', test_size: float = 0.2,
                   tune: bool = False, ensemble: bool = False):
    df = pd.read_csv(data_path)
    df = df[['text', 'label']].dropna()
    df = normalize_labels(df)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(df['text'].astype(str).tolist(), df['label'].astype(int).values, test_size=test_size, random_state=42, stratify=df['label'])

    preproc = build_preprocessor()
    X_train_p = preproc(X_train)
    X_test_p = preproc(X_test)
    fe = get_feature_extractor(features)
    fe.fit(X_train_p)
    Xtr = fe.transform(X_train_p)
    Xte = fe.transform(X_test_p)

    # Build classifier (with optional tuning / ensemble)
    if ensemble:
        lr = get_classifier('logreg').model
        rf = get_classifier('rf').model
        svm = get_classifier('svm').model
        from sklearn.model_selection import RandomizedSearchCV
        from sklearn.utils.fixes import loguniform
        # Light tuning for each base model to get better ensemble
        def tune_est(name, est):
            try:
                dist = get_param_distributions(name)
                search = RandomizedSearchCV(est, dist, n_iter=10, cv=3, n_jobs=-1, scoring='f1_weighted', random_state=42, verbose=0)
                search.fit(Xtr, y_train)
                return search.best_estimator_
            except Exception:
                est.fit(Xtr, y_train)
                return est
        if tune:
            lr = tune_est('logreg', lr)
            rf = tune_est('rf', rf)
            svm = tune_est('svm', svm)
        else:
            lr.fit(Xtr, y_train)
            rf.fit(Xtr, y_train)
            svm.fit(Xtr, y_train)
        clf = build_soft_voting(lr, rf, svm)
        clf.fit(Xtr, y_train)
    else:
        clf = get_classifier(model_name)
        if tune:
            from sklearn.model_selection import RandomizedSearchCV
            dist = get_param_distributions(model_name)
            search = RandomizedSearchCV(clf.model, dist, n_iter=15, cv=3, n_jobs=-1, scoring='f1_weighted', random_state=42, verbose=0)
            search.fit(Xtr, y_train)
            clf.model = search.best_estimator_
        else:
            clf.model.fit(Xtr, y_train)

    y_prob = clf.predict_proba(Xte)

    metrics = evaluate_model(y_test, y_prob)
    cm = np.array(metrics['confusion_matrix'])
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(clf, os.path.join(MODELS_DIR, 'model.pkl'))
    joblib.dump(fe, os.path.join(MODELS_DIR, 'features.pkl'))
    joblib.dump(preproc, os.path.join(MODELS_DIR, 'preprocessor.pkl'))
    label_mapping = {'REAL': 0, 'FAKE': 1}
    json.dump(label_mapping, open(os.path.join(MODELS_DIR, 'label_mapping.json'), 'w'))

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json.dump(metrics, open(os.path.join(MODELS_DIR, f'metrics_{stamp}.json'), 'w'))

    artifacts = {
        'model': clf,
        'feature_extractor': fe,
        'preprocessor': preproc,
        'label_mapping': label_mapping,
        'label_mapping_rev': {0: 'REAL', 1: 'FAKE'},
    }
    return artifacts, metrics, cm


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='data/sample_data.csv')
    parser.add_argument('--features', type=str, default='tfidf', choices=['tfidf','word2vec','bert_embed'])
    parser.add_argument('--model', type=str, default='logreg', choices=['logreg','rf','svm'])
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--tune', action='store_true')
    parser.add_argument('--ensemble', action='store_true')
    args = parser.parse_args()
    train_pipeline(args.data_path, args.features, args.model, args.test_size, tune=args.tune, ensemble=args.ensemble)
