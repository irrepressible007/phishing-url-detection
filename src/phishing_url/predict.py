"""Score URLs with the trained hostname model. The URL is never opened.

python -m phishing_url.predict https://example.com "http://login-paypa1.example.net/x"
"""

from __future__ import annotations

import argparse

import joblib

from .features import canonical_host
from .train import MODEL_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Score URLs by hostname. Never opens them.")
    parser.add_argument("urls", nargs="+")
    urls = parser.parse_args().urls
    if not MODEL_PATH.exists():
        parser.error("no trained model yet. Run: python -m phishing_url.train")

    bundle = joblib.load(MODEL_PATH)
    probability = bundle["model"].predict_proba([canonical_host(u) for u in urls])[:, 1]
    for url, p in zip(urls, probability, strict=True):
        verdict = "ALERT" if p > bundle["alert_threshold"] else "suspicious" if p > 0.5 else "ok"
        print(f"{p:6.3f}  {verdict:<10}  {url}")


if __name__ == "__main__":
    main()
