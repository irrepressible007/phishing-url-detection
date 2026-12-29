# Phishing URL detection: finding out why the model was 99% accurate

Models trained on the popular [PhiUSIIL dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
(235,795 URLs) often report over 99% accuracy. This project shows that the score comes mostly from how the dataset
was collected, removes the leaks one at a time, and measures how well phishing can be detected without them.

![Accuracy falls from 100% to 87% as leaks are closed, and harmless rewrites of safe URLs trigger false alarms](results/figures/leakage.png)

## Findings

**1. One line of code is enough.** Every legitimate URL in the dataset is written as `https://www.<domain>`
with nothing after it. The rule "anything else is phishing" scores **99.7%** with no machine learning.

**2. The precomputed columns hide a second leak.** `URLLength` counts the whole URL, but the letter, digit and symbol
counts skip the `https://www.` prefix. Subtracting one from the other gives the length of the prefix, which is 12 for
every legitimate URL and for 2.4% of phishing URLs. That subtraction alone scores **99.0%**, so dropping the `IsHTTPS`
column does not remove the HTTPS signal.

**3. A model that learns the format fails on ordinary URLs.** With features recomputed from the URL string, gradient
boosting scores 90.7%. Remove `www.` from the legitimate test URLs and it flags **100%** of them as phishing.

**4. Without the format, the task is much harder.** The final model sees only the hostname and is tested on domains it
has never seen. It reaches 86.7% accuracy and 0.906 ROC AUC, and those numbers are still flattered by the data, as
[explained below](#where-it-fails).

## Results

Accuracy on the test split, by what the model is allowed to see:

| Features | Logistic regression | Decision tree | Gradient boosting |
|---|---:|---:|---:|
| All dataset columns | 100.0% | 100.0% | 100.0% |
| Original coursework set, believed leak-free | 89.6% | 92.6% | 99.6% |
| Same ideas, recomputed from the URL string | 87.4% | 89.8% | 90.7% |
| **Hostname only, unseen domains** | 84.7% | 85.3% | **86.7%** |

The last row uses one row per hostname, so its class balance differs a little (62% legitimate, against 57%).

Models on the hostname task, with 3-fold cross-validation grouped by registered domain. Phishing is the positive class:

| Model | Accuracy | Precision | Recall | ROC AUC | Recall at 1% false alarms |
|---|---:|---:|---:|---:|---:|
| **Gradient boosting** | 0.866 | 0.944 | 0.693 | **0.904** | 0.652 |
| Random forest | 0.856 | 0.928 | 0.679 | 0.896 | 0.623 |
| Linear SVM | 0.846 | 0.926 | 0.653 | 0.886 | 0.578 |
| Logistic regression | 0.845 | 0.915 | 0.658 | 0.885 | 0.570 |
| Decision tree | 0.851 | 0.944 | 0.651 | 0.868 | 0.605 |
| AdaBoost | 0.819 | 0.905 | 0.591 | 0.841 | 0.471 |
| Always "legitimate" | 0.615 | n/a | 0.000 | 0.500 | 0.000 |

Gradient boosting was chosen on these folds and then scored once on 43,808 held-out hostnames: ROC AUC **0.906**. With
the alert threshold set on the training folds, it catches **66%** of phishing hosts and flags **0.9%** of legitimate ones.

### Where it fails

| Held-out hosts | Hostnames | Flagged as phishing (threshold 0.5) |
|---|---:|---:|
| Phishing under a subdomain (`login.example.app`) | 9,313 | 99.4% |
| Phishing on its own domain (`example.com`) | 7,536 | 32.3% |
| Legitimate, bare domain | 26,168 | 1.9% |
| Legitimate, with a subdomain | 791 | 19.5% |

Only 3% of the legitimate hosts have a subdomain, so "has a subdomain" is itself a trace of how the data was collected.
That rule alone scores 81.0%. On bare domains only, the model's ROC AUC drops to **0.794**, which is the most realistic
estimate this dataset can give.

This is a study of a dataset, not a working filter: it raises a false alarm on `docs.python.org`, for example. A
usable detector would need legitimate URLs with real paths and subdomains, and signals from outside the string, such as
domain age.

## How it works

- **Features:** 21 lexical statistics (lengths, character ratios, entropy, subdomain depth and others) plus TF-IDF on
  character 3- to 5-grams, all computed from the URL string. No page is ever opened.
- **No preprocessing leakage:** features are scikit-learn transformers fitted on the training rows only.
- **Grouped splits:** folds and the test set never share a registered domain, so the model cannot memorise
  `web.app` in training and be rewarded for it in testing.
- **Metrics:** phishing is the positive class, and recall is also reported at a 1% false-alarm rate, since an alert that
  fires on safe sites gets ignored.

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/irrepressible007/phishing-url-detection.git
cd phishing-url-detection
pip install -e ".[dev]"

python -m phishing_url.data       # download the dataset from UCI (15 MB)
python -m phishing_url.audit      # leak rules, ablation and stress test (about 2 min)
python -m phishing_url.train      # model comparison and final test (about 4 min)
python -m phishing_url.figures    # redraw the figures
python -m phishing_url.predict https://github.com/login http://paypal-login-verify.web.app/x
pytest
```

Timings are from a 12-thread desktop CPU. [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) tells the same
story with the data in view.

```
src/phishing_url/
  data.py       download, loading checks, hostname table, grouped split
  features.py   URL string to feature matrix
  models.py     the classifiers compared
  metrics.py    scores and alert thresholds
  audit.py      leak rules, ablation, stress test
  train.py      cross-validation, final test, saved model
  predict.py    score URLs from the command line
results/        every number quoted above, as CSV and JSON
tests/          39 tests
```

## Background

This began as a group project for CSE427 (Machine Learning) at BRAC University by Istiak Ahmmed Bishal, Alvy Siddiqee
Shawon and Md. Ameer Hamza. The group identified the page-content columns, `URLSimilarityIndex` and `IsHTTPS` as leaks
and compared seven classifiers on the remaining "leak-free" features, with gradient boosting reaching 98.8%.

This repository is a later rewrite. It corrects three things in that version:

- The "leak-free" features still contained the two leaks described above.
- Recall was computed with *legitimate* as the positive class. The random forest's 99% was recall on safe sites. It
  caught 69% of phishing.
- TLD frequencies and the n-gram vocabulary were fitted on all rows, including the test set.

KNN was in the original comparison and is left out here because it is slow to score and was not competitive in a trial run.

## Data

A. Prasad and S. Chandra, "PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on
similarity index and incremental learning", *Computers & Security*, vol. 136, 2024.
[doi:10.1016/j.cose.2023.103545](https://doi.org/10.1016/j.cose.2023.103545). Distributed by the UCI Machine Learning
Repository under CC BY 4.0. The CSV is downloaded by the script and is not included in this repository.
