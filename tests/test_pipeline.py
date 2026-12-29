import numpy as np
import pandas as pd
import pytest

from phishing_url import data
from phishing_url.audit import CHARACTER_COUNTS, hidden_prefix_length, rule_table
from phishing_url.features import make_features
from phishing_url.metrics import evaluate, flag_rates, scores, threshold_at_fpr
from phishing_url.models import make_models


@pytest.fixture
def raw():
    rows = [
        ("https://www.good.com", 1),
        ("https://www.fine.org", 1),
        ("http://bad.example.net/login", 0),
        ("https://docs.google.com/fake-form", 0),
        ("https://www.docs.google.com", 1),
        ("https://bad.example.net/other", 0),
    ]
    df = pd.DataFrame(rows, columns=["URL", "label"])
    df["y"] = 1 - df["label"]
    return df


def test_host_table_merges_spellings_and_drops_ambiguous_hosts(raw):
    table = data.host_table(raw).set_index("host")
    assert table["y"].to_dict() == {"good.com": 0, "fine.org": 0, "bad.example.net": 1}
    assert table.loc["bad.example.net", "domain"] == "example.net"


def test_grouped_split_never_shares_a_domain():
    table = pd.DataFrame(
        {
            "host": [f"h{i}.d{i // 4}.com" for i in range(200)],
            "domain": [f"d{i // 4}.com" for i in range(200)],
            "y": [(i // 4) % 2 for i in range(200)],
        }
    )
    train, test = data.grouped_split(table)
    assert set(table["domain"].iloc[train]).isdisjoint(table["domain"].iloc[test])
    assert sorted([*train, *test]) == list(range(200))


def test_truncated_csv_is_rejected(tmp_path):
    path = tmp_path / "partial.csv"
    path.write_text("URL,label\nhttps://www.a.com,1\n")
    with pytest.raises(ValueError, match="truncated"):
        data.load_raw(path)


def test_hidden_prefix_length():
    df = pd.DataFrame([{c: 0 for c in CHARACTER_COUNTS}])
    df["URLLength"], df["NoOfLettersInURL"] = 19, 7
    assert hidden_prefix_length(df).tolist() == [12]


def test_format_rule_needs_no_learning(raw):
    raw[["URLLength", *CHARACTER_COUNTS]] = 0
    rules = rule_table(raw).set_index("rule")
    assert rules.loc["Starts with https://www. and has no further slash", "accuracy"] == 1


def test_threshold_respects_the_false_positive_budget():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 5000)
    score = np.where(y == 1, rng.normal(1, 1, y.size), rng.normal(0, 1, y.size))
    rates = flag_rates(y, score, threshold_at_fpr(y, score, 0.01))
    assert rates["fpr"] <= 0.01
    assert rates["fpr"] == pytest.approx(0.01, abs=0.001)


def test_phishing_is_the_positive_class():
    result = evaluate(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.2, 0.3]), 0.5)
    assert (result["recall"], result["precision"]) == (0.5, 1.0)


@pytest.mark.parametrize("name", list(make_models()))
def test_every_model_trains_and_scores(name):
    hosts = [f"shop{i}.com" for i in range(60)] + [f"login-verify{i}.web.app" for i in range(60)]
    y = np.repeat([0, 1], 60)
    X = make_features(max_ngrams=30).fit_transform(hosts)
    model = make_models(n_jobs=1)[name].fit(X, y)
    score, threshold = scores(model, X)
    accuracy = ((score > threshold) == y).mean()
    assert score.shape == (120,)
    assert name == "Majority class" or accuracy > 0.95
