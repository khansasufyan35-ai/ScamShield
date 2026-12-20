
import os
import re
import ipaddress
import pickle
import joblib
import numpy as np
import pandas as pd
from urllib.parse import urlparse


def looks_like_url(text):
    """True when the text is one URL / domain / IP address, not a sentence."""
    text = (text or "").strip()

    if not text or any(ch.isspace() for ch in text):
        return False

    if re.match(r"^(https?|ftp)://\S+$", text, re.IGNORECASE):
        return True

    host = re.split(r"[/?#]", text, maxsplit=1)[0]
    host = host.split("@")[-1].split(":")[0]

    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        return True

    return bool(
        re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", host, re.IGNORECASE)
    )


def normalize_url(url):
    """Add https:// when the user typed only a domain."""
    url = url.strip()
    return url if "://" in url else "https://" + url


def explain_sms(model, text, top_n=6):
    """
    Spam probability and the words that pushed the decision toward
    spam (or toward normal) for one message.
    """
    info = {"spam_probability": None, "top_words": [], "safe_words": []}

    try:
        classes = list(model.classes_)
        spam_index = classes.index("spam")
        info["spam_probability"] = float(
            model.predict_proba([text])[0][spam_index] * 100
        )
    except Exception:
        spam_index = None

    try:
        prep = model[:-1]
        final = model.steps[-1][1]

        matrix = prep.transform([text])
        names = prep.get_feature_names_out()

        if hasattr(final, "coef_"):
            coef = final.coef_[0]
            if list(final.classes_)[1] != "spam":
                coef = -coef
        elif hasattr(final, "calibrated_classifiers_"):
            inner = [
                getattr(c, "estimator", None) or getattr(c, "base_estimator")
                for c in final.calibrated_classifiers_
            ]
            coef = np.mean([e.coef_[0] for e in inner], axis=0)
            if list(final.classes_)[1] != "spam":
                coef = -coef
        elif hasattr(final, "feature_log_prob_"):
            order = list(final.classes_)
            coef = (
                final.feature_log_prob_[order.index("spam")]
                - final.feature_log_prob_[order.index("ham")]
            )
        else:
            return info

        values = matrix.toarray()[0] * coef
        rows = []

        for index in np.nonzero(values)[0]:
            name = str(names[index])

            # keep readable word features, skip character n-grams
            if name.startswith("char__"):
                continue

            rows.append((name.replace("word__", ""), float(values[index])))

        rows.sort(key=lambda item: item[1], reverse=True)

        info["top_words"] = [
            {"word": w, "weight": round(v, 3)}
            for w, v in rows if v > 0
        ][:top_n]

        info["safe_words"] = [
            {"word": w, "weight": round(v, 3)}
            for w, v in reversed(rows) if v < 0
        ][:3]

    except Exception:
        pass

    return info


# Well-known domains. Matching is exact or a true subdomain, so
# "google.com.evil.com" and "evil.com/google.com" are NOT trusted.
TRUSTED_DOMAINS = {
    "google.com", "gmail.com", "youtube.com", "facebook.com", "instagram.com",
    "whatsapp.com", "wikipedia.org", "wikimedia.org", "github.com",
    "gitlab.com", "microsoft.com", "live.com", "office.com", "outlook.com",
    "apple.com", "icloud.com", "amazon.com", "linkedin.com", "twitter.com",
    "x.com", "reddit.com", "netflix.com", "spotify.com", "paypal.com",
    "ebay.com", "yahoo.com", "bing.com", "duckduckgo.com", "zoom.us",
    "dropbox.com", "adobe.com", "cloudflare.com", "stackoverflow.com",
    "stackexchange.com", "python.org", "pypi.org", "streamlit.io",
    "kaggle.com", "scikit-learn.org", "pydata.org", "numpy.org",
    "matplotlib.org", "openai.com", "chatgpt.com", "anthropic.com",
    "claude.ai", "mozilla.org", "medium.com", "quora.com", "bbc.com",
    "cnn.com", "nytimes.com", "who.int", "un.org", "w3.org", "oracle.com",
    "ibm.com", "intel.com", "nvidia.com", "salesforce.com", "slack.com",
    "telegram.org", "discord.com", "tiktok.com", "pinterest.com",
    "twitch.tv", "imdb.com", "canva.com", "notion.so", "trello.com",
    "atlassian.com", "daraz.pk", "dawn.com",
}

# Registries that only governments / universities can register under.
TRUSTED_SUFFIXES = (".gov.pk", ".edu.pk", ".gov")


# Brands that scammers often imitate, and words / endings seen in scam URLs.
IMPERSONATED_BRANDS = (
    "google", "gmail", "youtube", "facebook", "instagram", "whatsapp",
    "microsoft", "outlook", "apple", "icloud", "amazon", "linkedin",
    "twitter", "netflix", "paypal", "yahoo", "dropbox", "chatgpt",
    "openai", "easypaisa", "jazzcash", "binance"
)

SUSPICIOUS_TLDS = (
    ".xyz", ".top", ".click", ".tk", ".ml", ".ga", ".cf", ".gq",
    ".work", ".zip", ".country", ".loan", ".icu", ".buzz"
)

SUSPICIOUS_WORDS = (
    "login", "verify", "secure", "account", "update", "bank", "free",
    "prize", "claim", "gift", "confirm", "password", "signin", "wallet"
)


def is_trusted_domain(hostname):
    hostname = (hostname or "").lower().strip(".")

    if not hostname:
        return False

    if hostname.endswith(TRUSTED_SUFFIXES):
        return True

    return any(
        hostname == domain or hostname.endswith("." + domain)
        for domain in TRUSTED_DOMAINS
    )


class ScamShieldPredictor:

    def __init__(self):

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        model_path = os.path.join(
            BASE_DIR, "models", "scamshield_model.pkl"
        )

        feature_path = os.path.join(
            BASE_DIR, "models", "feature_names.pkl"
        )

        # train_model.py saves with joblib.dump(), so load with joblib.
        # (pickle.load on a joblib file gives "STACK_GLOBAL requires str")
        self.model = self._load_file(model_path)
        self.feature_names = list(self._load_file(feature_path))

        # Standard phishing website dataset features
        self.expected_features = [
            "having_IP_Address",
            "URL_Length",
            "Shortining_Service",
            "having_At_Symbol",
            "double_slash_redirecting",
            "Prefix_Suffix",
            "having_Sub_Domain",
            "SSLfinal_State",
            "Domain_registeration_length",
            "Favicon",
            "port",
            "HTTPS_token",
            "Request_URL",
            "URL_of_Anchor",
            "Links_in_tags",
            "SFH",
            "Submitting_to_email",
            "Abnormal_URL",
            "Redirect",
            "on_mouseover",
            "RightClick",
            "popUpWidnow",
            "Iframe",
            "age_of_domain",
            "DNSRecord",
            "web_traffic",
            "Page_Rank",
            "Google_Index",
            "Links_pointing_to_page",
            "Statistical_report"
        ]


    @staticmethod
    def _load_file(path):
        """Load a saved file with joblib, falling back to pickle."""
        try:
            return joblib.load(path)
        except Exception:
            with open(path, "rb") as file:
                return pickle.load(file)

    # ==========================================
    # 1. EXTRACT WEBSITE FEATURES
    # ==========================================

    def _feature_dict(self, url):

        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        hostname = parsed.hostname or ""
        path = parsed.path

        features = {}

        # IP Address
        try:
            ipaddress.ip_address(hostname)
            features["having_IP_Address"] = -1
        except ValueError:
            features["having_IP_Address"] = 1

        # URL Length
        if len(url) < 54:
            features["URL_Length"] = 1
        elif len(url) <= 75:
            features["URL_Length"] = 0
        else:
            features["URL_Length"] = -1

        # URL Shortening Services
        shortening_services = [
            "bit.ly", "tinyurl.com", "goo.gl",
            "t.co", "ow.ly", "is.gd",
            "buff.ly", "shorturl.at"
        ]

        if any(service in hostname for service in shortening_services):
            features["Shortining_Service"] = -1
        else:
            features["Shortining_Service"] = 1

        # @ Symbol
        features["having_At_Symbol"] = -1 if "@" in url else 1

        # Double Slash Redirecting
        if "//" in url[url.find("://") + 3:]:
            features["double_slash_redirecting"] = -1
        else:
            features["double_slash_redirecting"] = 1

        # Prefix and Suffix
        features["Prefix_Suffix"] = -1 if "-" in hostname else 1

        # Subdomain (dataset rule: ignore "www." and a country-code TLD)
        clean_host = hostname[4:] if hostname.startswith("www.") else hostname
        dot_count = clean_host.count(".")

        if re.search(
            r"\.(com|co|org|net|edu|gov|ac)\.[a-z]{2}$", clean_host
        ):
            dot_count -= 1

        if dot_count >= 3:
            features["having_Sub_Domain"] = -1
        elif dot_count == 2:
            features["having_Sub_Domain"] = 0
        else:
            features["having_Sub_Domain"] = 1

        # HTTPS / SSL
        features["SSLfinal_State"] = (
            1 if parsed.scheme.lower() == "https" else -1
        )

        # Domain Registration Length
        # Requires external domain registration information.
        features["Domain_registeration_length"] = 0

        # Favicon
        features["Favicon"] = 0

        # Port
        if parsed.port is not None and parsed.port not in [80, 443]:
            features["port"] = -1
        else:
            features["port"] = 1

        # HTTPS Token in Domain
        if "https" in hostname:
            features["HTTPS_token"] = -1
        else:
            features["HTTPS_token"] = 1

        # Website content-based features
        # These cannot be reliably measured from URL alone.

        features["Request_URL"] = 0
        features["URL_of_Anchor"] = 0
        features["Links_in_tags"] = 0
        features["SFH"] = 0

        # Email submission indicator
        if "mailto:" in url.lower():
            features["Submitting_to_email"] = -1
        else:
            features["Submitting_to_email"] = 1

        # Abnormal URL
        if hostname and hostname in url.lower():
            features["Abnormal_URL"] = 1
        else:
            features["Abnormal_URL"] = -1

        # Redirect
        features["Redirect"] = 0

        # Mouse Over
        features["on_mouseover"] = 0

        # Right Click
        features["RightClick"] = 0

        # Popup Window
        features["popUpWidnow"] = 0

        # Iframe
        features["Iframe"] = 0

        # Domain age
        features["age_of_domain"] = 0

        # DNS Record
        features["DNSRecord"] = 0

        # Web Traffic
        features["web_traffic"] = 0

        # Page Rank
        features["Page_Rank"] = 0

        # Google Index
        features["Google_Index"] = 0

        # Links pointing to page
        features["Links_pointing_to_page"] = 0

        # Statistical Report
        features["Statistical_report"] = 0

        return features

    def extract_features(self, url):

        # Maintain the exact feature order used during training.
        feature_data = pd.DataFrame([self._feature_dict(url)])

        feature_data = feature_data.reindex(
            columns=self.feature_names,
            fill_value=0
        )

        return feature_data

    # ==========================================
    # 1B. RULE-BASED RED FLAGS
    # ==========================================

    def rule_flags(self, url):
        """Return a list of (points, reason) for clear red flags."""

        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        netloc = parsed.netloc.lower()
        text = (hostname + parsed.path + (parsed.query or "")).lower()

        f = self._feature_dict(url)
        flags = []

        if f.get("having_IP_Address") == -1:
            flags.append((45, "The address is a raw IP number, not a domain name."))

        if f.get("having_At_Symbol") == -1:
            flags.append((40, "The URL contains an @ symbol that can hide the real destination."))

        if f.get("Shortining_Service") == -1:
            flags.append((30, "A link-shortening service hides the real destination."))

        if f.get("port") == -1:
            flags.append((25, "The URL uses an unusual port number."))

        if f.get("double_slash_redirecting") == -1:
            flags.append((25, "The URL has a hidden double-slash redirect."))

        if f.get("having_Sub_Domain") == -1:
            flags.append((15, "The domain has many subdomain levels."))

        if f.get("SSLfinal_State") == -1:
            flags.append((15, "The connection is not encrypted (no HTTPS)."))

        if f.get("Prefix_Suffix") == -1:
            flags.append((10, "The domain name contains a hyphen."))

        if f.get("URL_Length") == -1:
            flags.append((10, "The URL is unusually long."))

        brand = next((b for b in IMPERSONATED_BRANDS if b in netloc), None)

        if brand and not is_trusted_domain(hostname):
            flags.append((
                40,
                f'The address uses the brand name "{brand}" but is not the '
                f"official {brand} website."
            ))

        if hostname.endswith(SUSPICIOUS_TLDS):
            flags.append((20, "The domain ending is often used by scam sites."))

        words = [w for w in SUSPICIOUS_WORDS if w in text]

        if words:
            flags.append((
                min(24, 8 * len(words)),
                "The URL contains scam-style words: " + ", ".join(words[:4]) + "."
            ))

        return flags

    def rule_risk(self, url):
        return min(100, sum(points for points, _ in self.rule_flags(url)))

    # ==========================================
    # 2. PREDICT WEBSITE
    # ==========================================

    def predict_website(self, url):

        return self.predict_website_with_score(url)["result"]

    # ==========================================
    # 3. PREDICTION WITH RISK SCORE
    # ==========================================

    def predict_website_with_score(self, url):

        if is_trusted_domain(urlparse(url).hostname):
            return {
                "result": "Legitimate",
                "risk_score": 5.0,
                "risk_level": "Low",
                "trusted_domain": True
            }

        features = self.extract_features(url)

        prediction = self.model.predict(features)[0]

        if str(prediction).strip() in ["-1", "-1.0"]:
            result = "Phishing"
        elif str(prediction).strip() in ["1", "1.0"]:
            result = "Legitimate"
        else:
            result = str(prediction)

        # Get phishing probability from model
        if hasattr(self.model, "predict_proba"):

            probabilities = self.model.predict_proba(features)[0]

            classes = list(self.model.classes_)

            phishing_index = None

            for index, label in enumerate(classes):
                if str(label).strip() in ["-1", "-1.0"]:
                    phishing_index = index
                    break

            if phishing_index is not None:
                risk_score = float(
                    probabilities[phishing_index] * 100
                )
            else:
                risk_score = 100.0 if result == "Phishing" else 0.0

        else:
            # Fallback for models without predict_proba.
            risk_score = 100.0 if result == "Phishing" else 0.0

        # Combine the model's risk with the rule-based red flags.
        model_risk = max(0.0, min(100.0, risk_score))
        rules = self.rule_risk(url)

        risk_score = model_risk + (100.0 - model_risk) * rules / 100.0

        risk_score = round(
            max(0, min(100, risk_score)), 2
        )

        result = "Phishing" if risk_score >= 50 else "Legitimate"

        if risk_score >= 70:
            risk_level = "High"
        elif risk_score >= 40:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        return {
            "result": result,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "trusted_domain": False,
            "model_risk": round(model_risk, 2),
            "rule_risk": rules
        }

    # ==========================================
    # 4. EXPLAINABLE AI
    # ==========================================

    def explain_website(self, url):

        features = self.extract_features(url)

        reasons = []

        if is_trusted_domain(urlparse(url).hostname):
            reasons.append(
                "The domain is on the list of well-known trusted websites. "
                "This does not guarantee that every page on it is safe."
            )

        values = features.iloc[0].to_dict()

        # IP Address
        if values.get("having_IP_Address") == -1:
            reasons.append(
                "The URL uses an IP address instead of a regular domain name."
            )

        # URL Length
        if values.get("URL_Length") == -1:
            reasons.append(
                "The URL is relatively long, which can be a suspicious indicator."
            )
        elif values.get("URL_Length") == 1:
            reasons.append(
                "The URL is relatively short. Length alone does not establish safety."
            )

        # Shortening Service
        if values.get("Shortining_Service") == -1:
            reasons.append(
                "The URL uses a recognised URL shortening service."
            )

        # @ Symbol
        if values.get("having_At_Symbol") == -1:
            reasons.append(
                "The URL contains an @ symbol, which can disguise its destination."
            )

        # Double Slash
        if values.get("double_slash_redirecting") == -1:
            reasons.append(
                "An additional double slash appears in the URL path."
            )

        # Hyphen
        if values.get("Prefix_Suffix") == -1:
            reasons.append(
                "The domain contains a hyphen. This alone does not mean it is unsafe."
            )

        # Subdomain
        if values.get("having_Sub_Domain") == -1:
            reasons.append(
                "The domain contains multiple subdomain levels."
            )

        # HTTPS
        if values.get("SSLfinal_State") == -1:
            reasons.append(
                "The URL does not use HTTPS."
            )
        else:
            reasons.append(
                "The URL uses HTTPS, but encryption does not guarantee trustworthiness."
            )

        # Port
        if values.get("port") == -1:
            reasons.append(
                "The URL uses a non-standard port."
            )

        # HTTPS token
        if values.get("HTTPS_token") == -1:
            reasons.append(
                "The domain contains the word HTTPS, which may be misleading."
            )

        # Email
        if values.get("Submitting_to_email") == -1:
            reasons.append(
                "The URL contains a mailto reference."
            )

        # Extra red flags from the rule-based checks
        for points, reason in self.rule_flags(url):
            if (
                "brand name" in reason
                or "domain ending" in reason
                or "scam-style" in reason
            ):
                reasons.append(reason)

        # Unknown / unavailable features
        unavailable_features = [
            "Domain_registeration_length",
            "Favicon",
            "Request_URL",
            "URL_of_Anchor",
            "Links_in_tags",
            "SFH",
            "Redirect",
            "on_mouseover",
            "RightClick",
            "popUpWidnow",
            "Iframe",
            "age_of_domain",
            "DNSRecord",
            "web_traffic",
            "Page_Rank",
            "Google_Index",
            "Links_pointing_to_page",
            "Statistical_report"
        ]

        unknown_count = len(
            [f for f in unavailable_features if f not in self.feature_names]
        )

        if not reasons:
            reasons.append(
                "No obvious suspicious URL indicators were found in the extracted features."
            )

        return {
            "reasons": reasons,
            "unknown_features": unknown_count
        }
