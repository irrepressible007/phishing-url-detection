import numpy as np
import pytest

from phishing_url.features import (
    LEXICAL_FEATURES,
    LexicalFeatures,
    canonical_host,
    hostname,
    make_features,
    registered_domain,
    shannon_entropy,
    strip_scheme,
)


def lexical(text, fit_on=("example.com",)):
    row = LexicalFeatures().fit(list(fit_on)).transform([text])[0]
    return dict(zip(LEXICAL_FEATURES, row, strict=True))


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.Example.com/a?b=1#c", "www.example.com"),
        ("http://user:pw@evil.test:8080/x", "evil.test"),
        ("example.com/path", "example.com"),
        ("http://[2001:db8::1]:443/", "[2001:db8::1]:443"),
        ("https://example.com?next=http://other.org", "example.com"),
    ],
)
def test_hostname(url, expected):
    assert hostname(url) == expected


@pytest.mark.parametrize(
    "variant",
    [
        "https://www.example.co.uk",
        "http://example.co.uk",
        "https://example.co.uk/",
        "https://www.example.co.uk/about?x=1",
        "HTTPS://WWW.EXAMPLE.CO.UK",
        "example.co.uk:443",
    ],
)
def test_canonical_host_ignores_formatting(variant):
    """The property that closes the format leak: every spelling gives the same input."""
    assert canonical_host(variant) == "example.co.uk"


def test_www_is_only_removed_as_a_prefix():
    assert canonical_host("https://wwwhat.com") == "wwwhat.com"
    assert canonical_host("https://my.www.com") == "my.www.com"


def test_registered_domain():
    assert registered_domain("https://a.b.example.co.uk/x") == "example.co.uk"
    assert registered_domain("http://192.168.0.1/x") == "192.168.0.1"


def test_strip_scheme():
    assert strip_scheme("https://a.com/http://b.com") == "a.com/http://b.com"


def test_entropy():
    assert shannon_entropy("") == 0
    assert shannon_entropy("aaaa") == 0
    assert shannon_entropy("abcd") == pytest.approx(2)


def test_lexical_values():
    f = lexical("login-1.example.com/a?x=1&y=%20")
    assert f["length"] == 31
    assert f["host_length"] == 19
    assert f["n_subdomains"] == 1
    assert (f["n_equals"], f["n_question"], f["n_ampersand"]) == (2, 1, 1)
    assert f["n_percent_encoded"] == 1
    assert f["host_hyphens"] == 1
    assert f["n_keywords"] == 1
    assert f["is_ip"] == 0


def test_character_counts_add_up_to_the_length():
    """The dataset's own columns fail this check, which is how they leak the label."""
    f = lexical("www.a-b1.com/x?y=1&z=2")
    parts = ["n_letters", "n_digits", "n_equals", "n_question", "n_ampersand", "n_other_special"]
    assert sum(f[p] for p in parts) == f["length"]


def test_tld_frequency_is_learned_from_the_training_rows_only():
    fit_on = ["a.com", "b.com", "c.com", "d.org"]
    assert lexical("x.com", fit_on)["tld_frequency"] == 0.75
    assert lexical("x.dev", fit_on)["tld_frequency"] == 0


@pytest.mark.parametrize("odd", ["", "/", "http://", "münchen.de", "1.2.3.4", "a..b"])
def test_odd_input_gives_finite_features(odd):
    assert np.isfinite(LexicalFeatures().fit(["a.com"]).transform([odd])).all()


def test_feature_names_match_the_matrix():
    features = make_features(max_ngrams=20)
    X = features.fit_transform(["example.com", "login.example.org", "192.168.0.1"])
    assert X.shape[1] == len(features.get_feature_names_out())
