"""Scores, always with phishing as the positive class."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def scores(model, X) -> tuple[np.ndarray, float]:
    """Continuous scores and the threshold at which ``model.predict`` flips."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], 0.5
    return model.decision_function(X), 0.0


def threshold_at_fpr(y, score, fpr: float = 0.01) -> float:
    """Lowest threshold that flags at most ``fpr`` of the legitimate rows."""
    return float(np.quantile(score[np.asarray(y) == 0], 1 - fpr, method="higher"))


def flag_rates(y, score, threshold: float) -> dict[str, float]:
    y, flagged = np.asarray(y), np.asarray(score) > threshold
    return {"recall": float(flagged[y == 1].mean()), "fpr": float(flagged[y == 0].mean())}


def evaluate(y, score, threshold: float) -> dict[str, float]:
    predicted = (np.asarray(score) > threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "avg_precision": average_precision_score(y, score),
        "recall_at_1pct_fpr": flag_rates(y, score, threshold_at_fpr(y, score))["recall"],
    }
