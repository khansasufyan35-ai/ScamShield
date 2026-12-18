
# ==========================================
# SCAMSHIELD AI - OOP PREDICTION SYSTEM
# Website Phishing Detection + Risk Score
# + Explainable AI
# ==========================================

import joblib
import pandas as pd
from pathlib import Path
from urllib.parse import urlparse
import re
import ipaddress


class ScamShieldPredictor:

    def __init__(self):

        base_dir = Path(__file__).resolve().parent

        self.model = joblib.load(
            base_dir / "models" / "scamshield_model.pkl"
        )

        self.feature_names = joblib.load(
            base_dir / "models" / "feature_names.pkl"
        )

        # Common URL shortening services
        self.shortening_services = [
            "bit.ly",
            "tinyurl.com",
            "t.co",
            "goo.gl",
            "ow.ly",
            "is.gd",
            "buff.ly",
            "adf.ly",
            "bit.do",
            "cutt.ly",
            "shorturl.at",
            "rebrand.ly"
        ]

    # ======================================
    # FEATURE EXTRACTION
    # ======================================

    def extract_features(self, url):

        url = url.strip()

        if not re.match(r"^https?://", url, re.I):
            url = "https://" + url

        parsed = urlparse(url)

        domain = parsed.hostname or ""
        domain = domain.lower()

        path = parsed.path or ""

        full_url = url.lower()

        # Check whether domain is an IP address
        try:
            ipaddress.ip_address(domain)
            has_ip = True
        except ValueError:
            has_ip = False

        # URL length feature
        url_length = len(url)

        if url_length >= 75:
            url_length_feature = -1
        elif url_length >= 54:
            url_length_feature = 0
        else:
            url_length_feature = 1

        # Check URL shortening service
        is_shortened = any(
            service in domain
            for service in self.shortening_services
        )

        shortening_feature = -1 if is_shortened else 1

        # Check subdomains
        domain_parts = domain.split(".")

        if domain.startswith("www."):
            domain_parts = domain_parts[1:]

        subdomain_count = max(
            len(domain_parts) - 2,
            0
        )

        if subdomain_count >= 2:
            subdomain_feature = -1
        elif subdomain_count == 1:
            subdomain_feature = 0
        else:
            subdomain_feature = 1

        # HTTPS feature
        is_https = parsed.scheme.lower() == "https"

        ssl_feature = 1 if is_https else -1

        # Check unusual port
        try:
            port = parsed.port
        except ValueError:
            port = None

        if port is None or port in [80, 443]:
            port_feature = 1
        else:
            port_feature = -1

        # Check @ symbol
        at_symbol_feature = -1 if "@" in url else 1

        # Check double slash redirecting
        double_slash_position = url.find("//", 7)

        if double_slash_position >= 0:
            double_slash_feature = -1
        else:
            double_slash_feature = 1

        # Check prefix and suffix
        prefix_suffix_feature = (
            -1 if "-" in domain else 1
        )

        # Check HTTPS token in domain
        https_token_feature = (
            -1 if "https" in domain else 1
        )

        # Check mailto
        submitting_email_feature = (
            -1 if "mailto:" in full_url else 1
        )

        # Abnormal URL heuristic
        if "@" in url or domain == "":
            abnormal_url_feature = -1
        else:
            abnormal_url_feature = 1

        # Build feature dictionary
        features = {

            "having_IP_Address":
                -1 if has_ip else 1,

            "URL_Length":
                url_length_feature,

            "Shortining_Service":
                shortening_feature,

            "having_At_Symbol":
                at_symbol_feature,

            "double_slash_redirecting":
                double_slash_feature,

            "Prefix_Suffix":
                prefix_suffix_feature,

            "having_Sub_Domain":
                subdomain_feature,

            "SSLfinal_State":
                ssl_feature,

            # External domain information unavailable
            "Domain_registeration_length": 0,

            "Favicon": 0,

            "port":
                port_feature,

            "HTTPS_token":
                https_token_feature,

            # Actual webpage analysis unavailable
            "Request_URL": 0,

            "URL_of_Anchor": 0,

            "Links_in_tags": 0,

            "SFH": 0,

            "Submitting_to_email":
                submitting_email_feature,

            "Abnormal_URL":
                abnormal_url_feature,

            "Redirect": 0,

            "on_mouseover": 0,

            "RightClick": 0,

            "popUpWidnow": 0,

            "Iframe": 0,

            "age_of_domain": 0,

            "DNSRecord": 0,

            "web_traffic": 0,

            "Page_Rank": 0,

            "Google_Index": 0,

            "Links_pointing_to_page": 0,

            "Statistical_report": 0
        }

        # Keep exact feature order used during training
        ordered_features = [
            features[col]
            for col in self.feature_names
        ]

        return pd.DataFrame(
            [ordered_features],
            columns=self.feature_names
        )

    # ======================================
    # EXPLAINABLE AI
    # ======================================

    def explain_website(self, url):

        data = self.extract_features(url)

        # Convert feature row to dictionary
        features = data.iloc[0].to_dict()

        explanations = []

        # IP Address
        if features.get("having_IP_Address") == -1:
            explanations.append(
                "The URL uses an IP address instead of "
                "a regular domain name."
            )

        # URL Length
        if features.get("URL_Length") == -1:
            explanations.append(
                "The URL is very long. Long URLs can sometimes "
                "make the address difficult to inspect."
            )

        elif features.get("URL_Length") == 0:
            explanations.append(
                "The URL length is in the medium range "
                "according to the dataset's feature encoding."
            )

        # URL Shortening Service
        if features.get("Shortining_Service") == -1:
            explanations.append(
                "The URL appears to use a URL shortening service. "
                "Its final destination may not be obvious."
            )

        # @ Symbol
        if features.get("having_At_Symbol") == -1:
            explanations.append(
                "The URL contains an @ symbol, which can sometimes "
                "be used in misleading addresses."
            )

        # Double Slash Redirecting
        if features.get("double_slash_redirecting") == -1:
            explanations.append(
                "The URL contains an additional double-slash "
                "pattern that may be worth checking."
            )

        # Prefix and Suffix
        if features.get("Prefix_Suffix") == -1:
            explanations.append(
                "The domain contains a hyphen. This is not always "
                "dangerous, but should be checked carefully."
            )

        # Subdomains
        if features.get("having_Sub_Domain") == -1:
            explanations.append(
                "The domain contains multiple subdomains."
            )

        elif features.get("having_Sub_Domain") == 0:
            explanations.append(
                "The domain contains one subdomain."
            )

        # HTTPS
        if features.get("SSLfinal_State") == -1:
            explanations.append(
                "The URL does not use HTTPS."
            )

        elif features.get("SSLfinal_State") == 1:
            explanations.append(
                "The URL uses HTTPS. This encrypts the connection "
                "but does not guarantee that the website is trustworthy."
            )

        # Unusual Port
        if features.get("port") == -1:
            explanations.append(
                "The URL uses a port other than the commonly "
                "expected ports."
            )

        # HTTPS Token in Domain
        if features.get("HTTPS_token") == -1:
            explanations.append(
                "The domain contains the word 'https'. "
                "This word in a domain does not itself make "
                "a website secure."
            )

        # Email Submission
        if features.get("Submitting_to_email") == -1:
            explanations.append(
                "The URL contains a mailto pattern related "
                "to email submission."
            )

        # Abnormal URL
        if features.get("Abnormal_URL") == -1:
            explanations.append(
                "The URL has an abnormal pattern according "
                "to the feature extraction rule."
            )

        # Features that are currently unknown
        unknown_features = [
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

        unknown_count = sum(
            1
            for name in unknown_features
            if features.get(name) == 0
        )

        # If no indicators were found
        if not explanations:
            explanations.append(
                "No selected suspicious URL indicators "
                "were detected."
            )

        return {
            "reasons": explanations,
            "unknown_features": unknown_count
        }

    # ======================================
    # BASIC WEBSITE PREDICTION
    # ======================================

    def predict_website(self, url):

        data = self.extract_features(url)

        prediction = self.model.predict(data)[0]

        if str(prediction).strip() == "-1":
            result = "PHISHING WEBSITE"
        else:
            result = "LEGITIMATE WEBSITE"

        return result

    # ======================================
    # WEBSITE PREDICTION + RISK SCORE
    # ======================================

    def predict_website_with_score(self, url):

        data = self.extract_features(url)

        prediction = self.model.predict(data)[0]

        if str(prediction).strip() == "-1":
            result = "PHISHING WEBSITE"
        else:
            result = "LEGITIMATE WEBSITE"

        risk_score = None
        risk_level = "Unavailable"

        # Check model probability support
        if hasattr(self.model, "predict_proba"):

            probabilities = self.model.predict_proba(data)[0]

            model_classes = self.model.classes_

            phishing_index = None

            for index, label in enumerate(model_classes):

                if str(label).strip() == "-1":
                    phishing_index = index
                    break

            if phishing_index is not None:

                risk_score = round(
                    float(probabilities[phishing_index]) * 100
                )

                if risk_score >= 70:
                    risk_level = "High"

                elif risk_score >= 40:
                    risk_level = "Medium"

                else:
                    risk_level = "Low"

        return {
            "result": result,
            "risk_score": risk_score,
            "risk_level": risk_level
        }


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    scanner = ScamShieldPredictor()

    print("\n================================")
    print("       SCAMSHIELD AI")
    print("================================")

    website = input("\nEnter Website URL: ")

    result = scanner.predict_website_with_score(
        website
    )

    print("\nWebsite Analysis Result:")
    print(result["result"])

    print("\nPhishing Risk Score:")

    if result["risk_score"] is not None:

        print(f'{result["risk_score"]}%')

        print(f'Risk Level: {result["risk_level"]}')

    else:
        print(
            "Probability score is not available "
            "for this model."
        )

    # Explainable AI output
    explanation = scanner.explain_website(website)

    print("\nWhy This Result?")

    for reason in explanation["reasons"]:
        print("-", reason)

    print(
        "\nUnknown features:",
        explanation["unknown_features"]
    )

    print("\n================================")
