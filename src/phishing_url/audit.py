"""How much of the accuracy on PhiUSIIL comes from how the dataset was built?

    python -m phishing_url.audit     # about two minutes, writes results/audit_*.csv

1. Rules: two one-line rules, no learning involved.
2. Ablation: the same three models on four versions of the features.
3. Stress test: harmless rewrites of legitimate URLs, scored by a model trained on full URLs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from .data import RESULTS, SEED, grouped_split, host_table, load_raw
from .features import KEYWORDS, make_features, shannon_entropy, strip_scheme
from .metrics import evaluate, scores
from .models import make_models

# The dataset columns the original coursework kept as "leak-free".
COURSEWORK_COLUMNS = [
    "URLLength", "DomainLength", "IsDomainIP", "CharContinuationRate", "TLDLength",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL",
]  # fmt: skip
CHARACTER_COUNTS = [
    "NoOfLettersInURL", "NoOfDegitsInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
    "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
]  # fmt: skip
AUDIT_MODELS = ["Logistic regression", "Decision tree", "Gradient boosting"]

REWRITES = {
    "unchanged": lambda url: url,
    "without www.": lambda url: url.replace("://www.", "://", 1),
    "with trailing /": lambda url: url + "/",
    "with /about": lambda url: url + "/about",
}


def hidden_prefix_length(df: pd.DataFrame) -> pd.Series:
    """URLLength counts the whole URL; the character counts skip ``https://www.``.

    The difference is the length of the skipped prefix, which reveals both the scheme and
    the ``www.`` even though neither is a feature.
    """
    return df["URLLength"] - df[CHARACTER_COUNTS].sum(axis=1)


def rule_table(df: pd.DataFrame) -> pd.DataFrame:
    url = df["URL"]
    rest = url.map(strip_scheme)
    says_legitimate = {
        "Always answer 'legitimate'": pd.Series(True, index=df.index),
        "Starts with https://www. and has no further slash": (
            url.str.startswith("https://www.") & ~rest.str.contains("/")
        ),
        "URLLength - sum(character counts) == 12": hidden_prefix_length(df) == 12,
    }
    y = df["y"]
    return pd.DataFrame(
        {
            "rule": name,
            "accuracy": ((~legit).astype(int) == y).mean(),
            "phishing_caught": (~legit)[y == 1].mean(),
            "legitimate_flagged": (~legit)[y == 0].mean(),
        }
        for name, legit in says_legitimate.items()
    )


def _all_columns(df, train, test):
    X = df.drop(columns=["label", "y"]).select_dtypes("number").to_numpy(dtype=float)
    return X[train], X[test]


def _coursework(df, train, test):
    """The original feature set, except that everything learned is learned on ``train``."""
    host, url = df["Domain"].astype(str), df["URL"]
    X = df[COURSEWORK_COLUMNS].astype(float)
    frequency = df["TLD"].iloc[train].value_counts(normalize=True)
    X["tld_frequency"] = df["TLD"].map(frequency).fillna(0.0)
    X["entropy"] = host.map(shannon_entropy)
    X["hyphens"] = host.str.count("-")
    X["keywords"] = [sum(k in u.lower() for k in KEYWORDS) for u in url]
    X["digit_letter"] = host.str.count("[0-9]") / (host.str.count("[A-Za-z]") + 1)
    X = X.to_numpy()

    text = url.map(strip_scheme).to_numpy()
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=500)
    train_text, test_text = tfidf.fit_transform(text[train]), tfidf.transform(text[test])
    return (
        hstack([csr_matrix(X[train]), train_text]).tocsr(),
        hstack([csr_matrix(X[test]), test_text]).tocsr(),
    )


def _score_view(view: str, X_train, X_test, y_train, y_test):
    models = make_models()
    rows = []
    for name in AUDIT_MODELS:
        model = models[name].fit(X_train, y_train)
        rows.append({"features": view, "model": name, **evaluate(y_test, *scores(model, X_test))})
    return rows, models


def _run_view(view: str, df: pd.DataFrame):
    y = df["y"].to_numpy()
    train, test = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED)
    stress = []

    if view == "All dataset columns":
        X_train, X_test = _all_columns(df, train, test)
    elif view == "Coursework 'leak-free' set":
        X_train, X_test = _coursework(df, train, test)
    elif view == "Same ideas, recomputed from the URL":
        text = df["URL"].map(strip_scheme).to_numpy()
        features = make_features()
        X_train, X_test = features.fit_transform(text[train]), features.transform(text[test])
    else:
        table = host_table(df)
        y, host = table["y"].to_numpy(), table["host"].to_numpy()
        train, test = grouped_split(table)
        features = make_features()
        X_train, X_test = features.fit_transform(host[train]), features.transform(host[test])

    rows, models = _score_view(view, X_train, X_test, y[train], y[test])

    if view == "Same ideas, recomputed from the URL":
        legitimate = df["URL"].iloc[test][y[test] == 0]
        for rewrite, apply in REWRITES.items():
            X = features.transform([strip_scheme(apply(u)) for u in legitimate])
            for name in AUDIT_MODELS:
                score, threshold = scores(models[name], X)
                stress.append(
                    {"rewrite": rewrite, "model": name, "flagged": (score > threshold).mean()}
                )
    return rows, stress


VIEWS = [
    "All dataset columns",
    "Coursework 'leak-free' set",
    "Same ideas, recomputed from the URL",
    "Hostname only, unseen domains",
]


def main() -> None:
    df = load_raw()
    RESULTS.mkdir(exist_ok=True)

    rules = rule_table(df)
    rules.to_csv(RESULTS / "audit_rules.csv", index=False, float_format="%.4f")
    print(rules.round(4).to_string(index=False), "\n")

    # URL duplicates would otherwise put the same row in train and test.
    unique = df.drop_duplicates("URL").reset_index(drop=True)
    output = Parallel(n_jobs=len(VIEWS), inner_max_num_threads=3)(
        delayed(_run_view)(view, unique) for view in VIEWS
    )
    ablation = pd.DataFrame([row for rows, _ in output for row in rows])
    stress = pd.DataFrame([row for _, rows in output for row in rows])
    ablation.to_csv(RESULTS / "audit_ablation.csv", index=False, float_format="%.4f")
    stress.to_csv(RESULTS / "audit_stress_test.csv", index=False, float_format="%.4f")
    print(ablation.round(4).to_string(index=False), "\n")
    print(stress.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
