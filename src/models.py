from dataclasses import dataclass
from typing import Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier


@dataclass
class ClassifierWrapper:
    name: str
    model: object

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def get_classifier(name: str = 'logreg') -> ClassifierWrapper:
    if name == 'logreg':
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', C=1.0)
        return ClassifierWrapper(name='logreg', model=clf)
    elif name == 'rf':
        clf = RandomForestClassifier(n_estimators=400, random_state=42)
        return ClassifierWrapper(name='rf', model=clf)
    elif name == 'svm':
        clf = SVC(kernel='linear', probability=True, class_weight='balanced', C=1.0)
        return ClassifierWrapper(name='svm', model=clf)
    else:
        raise ValueError(f'Unknown model: {name}')


def get_param_distributions(name: str):
    """Return a small hyperparameter search space for RandomizedSearchCV."""
    if name == 'logreg':
        return {
            'C': [0.1, 0.5, 1.0, 2.0, 5.0],
            'penalty': ['l2'],
            'solver': ['lbfgs'],
        }
    elif name == 'rf':
        return {
            'n_estimators': [200, 400, 600],
            'max_depth': [None, 10, 20, 40],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        }
    elif name == 'svm':
        return {
            'C': [0.25, 0.5, 1.0, 2.0],
            'kernel': ['linear'],
        }
    else:
        raise ValueError(f'Unknown model for param distributions: {name}')


def build_soft_voting(logreg_model, rf_model, svm_model) -> ClassifierWrapper:
    """Create a soft-voting ensemble over given base estimators (already configured, will be fitted later)."""
    voting = VotingClassifier(
        estimators=[('lr', logreg_model), ('rf', rf_model), ('svm', svm_model)],
        voting='soft',
        flatten_transform=True,
    )
    return ClassifierWrapper(name='voting', model=voting)
