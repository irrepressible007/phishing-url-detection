"""The classifiers that are compared. Each takes the matrix built by ``make_features``."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .data import SEED


def _to_dense(X):
    """HistGradientBoosting needs a dense array; float32 halves the memory."""
    return (X.toarray() if hasattr(X, "toarray") else X).astype("float32")


def make_models(n_jobs: int = 4) -> dict:
    return {
        "Majority class": DummyClassifier(strategy="prior"),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=SEED),
        "Logistic regression": make_pipeline(MaxAbsScaler(), LogisticRegression(max_iter=1000)),
        "Linear SVM": make_pipeline(MaxAbsScaler(), LinearSVC(random_state=SEED)),
        "Decision tree": DecisionTreeClassifier(max_depth=10, random_state=SEED),
        "Random forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=5, n_jobs=n_jobs, random_state=SEED
        ),
        "Gradient boosting": make_pipeline(
            FunctionTransformer(_to_dense, accept_sparse=True),
            HistGradientBoostingClassifier(random_state=SEED),
        ),
    }
