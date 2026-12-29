"""URL -> feature matrix, using nothing but the URL string.

Everything here is a scikit-learn transformer that learns only from the rows passed
to ``fit``. Put inside a ``Pipeline``, the TLD frequencies and the n-gram vocabulary
therefore come from the training split alone.
"""

from __future__ import annotations

import ipaddress
import re
from collections import Counter
from math import log2
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

# Uses the public-suffix snapshot bundled with tldextract, so results do not depend
# on network access or on the day the code is run.
_split_domain = tldextract.TLDExtract(suffix_list_urls=())

_SCHEME = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_WWW = re.compile(r"^www\d?\.", re.IGNORECASE)
_LETTER_RUN = re.compile(r"[a-zA-Z]+")
_DIGIT_RUN = re.compile(r"[0-9]+")
_SPECIAL_RUN = re.compile(r"[^a-zA-Z0-9]+")
_PERCENT_ENCODED = re.compile(r"%[0-9a-fA-F]{2}")

KEYWORDS = (
    "secure", "account", "login", "verify", "update", "banking", "confirm", "signin",
    "password", "ebay", "paypal", "amazon", "apple", "microsoft", "support",
)  # fmt: skip

LEXICAL_FEATURES = [
    "length", "host_length", "is_ip", "tld_length", "n_subdomains",
    "n_letters", "letter_ratio", "n_digits", "digit_ratio",
    "n_equals", "n_question", "n_ampersand", "n_other_special", "special_ratio",
    "n_percent_encoded", "char_continuation",
    "host_entropy", "host_hyphens", "host_digit_letter_ratio", "n_keywords",
    "tld_frequency",
]  # fmt: skip


def strip_scheme(url: str) -> str:
    """``https://www.a.com/x`` -> ``www.a.com/x``."""
    return _SCHEME.sub("", url.strip())


def hostname(url: str) -> str:
    """Host of a URL, lower-cased, without user info or port. Accepts missing schemes."""
    netloc = urlsplit("//" + strip_scheme(url)).netloc
    host = netloc.rsplit("@", 1)[-1]
    if not host.startswith("["):  # leave IPv6 literals alone
        host = host.split(":", 1)[0]
    return host.lower().rstrip(".")


def canonical_host(url: str) -> str:
    """Hostname without a leading ``www.``: the part that is not a formatting choice."""
    return _WWW.sub("", hostname(url))


def registered_domain(url: str) -> str:
    """``a.b.example.co.uk`` -> ``example.co.uk``. Falls back to the host (IPs etc.)."""
    host = hostname(url)
    return _split_domain(host).top_domain_under_public_suffix or host


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum(c / n * log2(c / n) for c in Counter(text).values())


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def _longest(pattern: re.Pattern, text: str) -> int:
    return max((len(run) for run in pattern.findall(text)), default=0)


def _lexical_row(text: str) -> tuple[list[float], str]:
    host = hostname(text)
    is_ip = _is_ip(host)
    parts = _split_domain(host)
    tld = "" if is_ip else parts.suffix
    n = max(len(text), 1)

    letters = sum(c.isalpha() for c in text)
    digits = sum(c.isdigit() for c in text)
    equals, question, ampersand = text.count("="), text.count("?"), text.count("&")
    special = len(text) - letters - digits
    host_letters = sum(c.isalpha() for c in host)
    host_digits = sum(c.isdigit() for c in host)
    longest_runs = sum(_longest(p, text) for p in (_LETTER_RUN, _DIGIT_RUN, _SPECIAL_RUN))
    lowered = text.lower()

    row = [
        len(text), len(host), is_ip, len(tld),
        len(parts.subdomain.split(".")) if parts.subdomain else 0,
        letters, letters / n, digits, digits / n,
        equals, question, ampersand, special - equals - question - ampersand, special / n,
        len(_PERCENT_ENCODED.findall(text)), longest_runs / n,
        shannon_entropy(host), host.count("-"), host_digits / (host_letters + 1),
        sum(k in lowered for k in KEYWORDS),
    ]  # fmt: skip
    return row, tld


class LexicalFeatures(TransformerMixin, BaseEstimator):
    """Hand-crafted counts and ratios, plus how common the TLD is in the training data."""

    def fit(self, X, y=None):
        tlds = pd.Series([_lexical_row(text)[1] for text in X])
        self.tld_frequency_ = tlds.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        rows = []
        for text in X:
            row, tld = _lexical_row(text)
            rows.append([*row, self.tld_frequency_.get(tld, 0.0)])
        return np.asarray(rows, dtype=np.float64).reshape(-1, len(LEXICAL_FEATURES))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(LEXICAL_FEATURES, dtype=object)


def make_features(max_ngrams: int = 500) -> FeatureUnion:
    """Lexical statistics + TF-IDF character 3- to 5-grams."""
    ngrams = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=max_ngrams)
    return FeatureUnion(
        [("lexical", LexicalFeatures()), ("ngram", ngrams)], verbose_feature_names_out=False
    )
