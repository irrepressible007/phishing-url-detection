"""Compare models on hostnames, pick one by cross-validation, test it once.

    python -m phishing_url.train     # a few minutes, writes results/ and models/

Folds and the final test set are split by registered domain, so a model is never scored
on a domain it was trained on.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .data import RESULTS, ROOT, SEED, grouped_split, host_table, load_raw
from .features import make_features
from .metrics import evaluate, flag_rates, scores, threshold_at_fpr
from .models import make_models

MODEL_PATH = ROOT / "models" / "host_model.joblib"
N_FOLDS = 3


def _run_fold(fold: int, train, valid, host, y):
    features = make_features()
    X_train, X_valid = features.fit_transform(host[train]), features.transform(host[valid])
    rows, out_of_fold = [], {}
    for name, model in make_models().items():
        score, threshold = scores(model.fit(X_train, y[train]), X_valid)
        rows.append({"model": name, "fold": fold, **evaluate(y[valid], score, threshold)})
        out_of_fold[name] = score
    return rows, valid, out_of_fold


def main() -> None:
    table = host_table(load_raw())
    host, y, domain = (table[c].to_numpy() for c in ("host", "y", "domain"))
    dev, test = grouped_split(table)
    host_dev, y_dev = host[dev], y[dev]

    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = Parallel(n_jobs=N_FOLDS, inner_max_num_threads=4)(
        delayed(_run_fold)(i, train, valid, host_dev, y_dev)
        for i, (train, valid) in enumerate(splitter.split(host_dev, y_dev, domain[dev]))
    )
    cv = pd.DataFrame([row for rows, _, _ in folds for row in rows]).drop(columns="fold")
    summary = cv.groupby("model").agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.sort_values("roc_auc_mean", ascending=False)
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "cv_comparison.csv", float_format="%.4f")
    print(summary.filter(like="mean").round(4).to_string(), "\n")

    # Alert threshold: 1% false alarms, set on out-of-fold scores and not on the test set.
    best = summary.index[0]
    oof = np.empty(len(dev))
    for _, valid, out_of_fold in folds:
        oof[valid] = out_of_fold[best]
    alert_threshold = threshold_at_fpr(y_dev, oof)

    model = Pipeline([("features", make_features()), ("model", make_models(n_jobs=-1)[best])])
    model.fit(host_dev, y_dev)
    score, threshold = scores(model, host[test])
    at_alert = flag_rates(y[test], score, alert_threshold)
    result = {
        "model": best,
        "n_dev": len(dev),
        "n_test": len(test),
        "phishing_share_test": float(y[test].mean()),
        "default_threshold": evaluate(y[test], score, threshold),
        "alert_threshold": {"value": alert_threshold, **at_alert},
    }
    (RESULTS / "test_result.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame({"y": y[test], "score": score}).to_csv(
        RESULTS / "test_scores.csv.gz", index=False, float_format="%.5f"
    )
    print(json.dumps(result, indent=2))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "alert_threshold": alert_threshold}, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
