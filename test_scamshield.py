"""
Automatic tests for ScamShield AI.

Run:  python -m pytest -q
(pip install pytest first)
"""

import os
import pickle
import socket

import pytest

import predict
from predict import (
    ScamShieldPredictor,
    explain_sms,
    is_trusted_domain,
    live_checks,
    live_flags,
    looks_like_url,
    normalize_url,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_READY = all(
    os.path.exists(os.path.join(BASE_DIR, "models", name))
    for name in ("scamshield_model.pkl", "feature_names.pkl", "sms_model.pkl")
)

needs_models = pytest.mark.skipif(
    not MODELS_READY, reason="Run train_model.py and train_sms_model.py first"
)


# ---------- URL vs message detection ----------

@pytest.mark.parametrize("text", [
    "https://www.google.com",
    "google.com",
    "www.example.pk/login",
    "http://192.168.1.1/login/verify-account.php",
    "http://bit.ly/3xYz@free-prize",
])
def test_looks_like_url_true(text):
    assert looks_like_url(text)


@pytest.mark.parametrize("text", [
    "Hi, are you coming to class today?",
    "Call now www.abc.com to claim",
    "hello",
    "",
])
def test_looks_like_url_false(text):
    assert not looks_like_url(text)


def test_normalize_url():
    assert normalize_url("example.com") == "https://example.com"
    assert normalize_url("http://example.com") == "http://example.com"


# ---------- trusted domains ----------

def test_trusted_domains():
    assert is_trusted_domain("www.google.com")
    assert is_trusted_domain("hec.gov.pk")


@pytest.mark.parametrize("host", [
    "google.com.evil-site.com",
    "evil.com",
    "notgoogle.com",
    "",
    None,
])
def test_lookalikes_not_trusted(host):
    assert not is_trusted_domain(host)


# ---------- website predictions ----------

@needs_models
def test_website_predictions():
    p = ScamShieldPredictor()

    safe = p.predict_website_with_score("https://www.wikipedia.org")
    assert safe["result"] == "Legitimate" and safe["risk_level"] == "Low"

    for bad in [
        "http://192.168.1.1/login/verify-account.php",
        "http://bit.ly/3xYz@free-prize",
        "https://google.com.evil-site.com/login",
        "http://secure-paypal-login.verify-account.example.com/update",
    ]:
        assert p.predict_website_with_score(bad)["result"] == "Phishing", bad


@needs_models
def test_risk_score_is_a_valid_percentage():
    p = ScamShieldPredictor()
    for url in ["https://example.com", "http://a-b.xyz/login", "https://github.com"]:
        score = p.predict_website_with_score(url)["risk_score"]
        assert 0 <= score <= 100


# ---------- SMS model ----------

@needs_models
def test_sms_predictions_and_explanation():
    with open(os.path.join(BASE_DIR, "models", "sms_model.pkl"), "rb") as f:
        model = pickle.load(f)

    spam = "URGENT! You have won a cash reward. Claim now."
    ham = "Hi, are you coming to class today?"

    assert model.predict([spam])[0] == "spam"
    assert model.predict([ham])[0] == "ham"

    info = explain_sms(model, spam)
    assert info["spam_probability"] > 50
    assert len(info["top_words"]) > 0


# ---------- live checks (network is faked) ----------

def test_live_check_missing_domain(monkeypatch):
    def no_such_domain(*args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "not known")

    monkeypatch.setattr(socket, "getaddrinfo", no_such_domain)
    monkeypatch.setattr(predict, "_internet_available", lambda: True)

    result = live_checks("https://missing-domain-example.com")

    assert result["dns_ok"] is False
    assert live_flags(result)


def test_live_check_offline_is_not_a_failure(monkeypatch):
    def no_such_domain(*args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "not known")

    monkeypatch.setattr(socket, "getaddrinfo", no_such_domain)
    monkeypatch.setattr(predict, "_internet_available", lambda: False)

    result = live_checks("https://example.com")

    assert result["dns_ok"] is None
    assert live_flags(result) == []
