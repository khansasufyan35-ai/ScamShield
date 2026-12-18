
import streamlit as st
from pathlib import Path
import pickle
import html
import pandas as pd
from datetime import datetime

from predict import ScamShieldPredictor


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ScamShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent


# ==========================================
# SESSION STATE
# ==========================================

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Scanner"


def save_scan_history(
    scan_type,
    scanned_item,
    prediction,
    risk_score=None,
    risk_level=None
):
    record = {
        "Date & Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Type": scan_type,
        "Scanned Item": scanned_item,
        "Result": prediction,
        "Risk Score (%)": (
            risk_score if risk_score is not None else "N/A"
        ),
        "Risk Level": (
            risk_level if risk_level is not None else "N/A"
        )
    }

    st.session_state.scan_history.insert(0, record)


# ==========================================
# LOAD CSS
# ==========================================

CSS_PATH = BASE_DIR / "style.css"

if CSS_PATH.exists():
    css = CSS_PATH.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")
else:
    st.warning("style.css file not found!")


# ==========================================
# LOAD WEBSITE MODEL
# ==========================================

@st.cache_resource
def load_website_scanner():
    return ScamShieldPredictor()


try:
    scanner = load_website_scanner()
except Exception as error:
    scanner = None
    st.error(f"Website model loading error: {error}")


# ==========================================
# LOAD SMS MODEL
# ==========================================

@st.cache_resource
def load_sms_model():

    model_path = BASE_DIR / "models" / "sms_model.pkl"

    with open(model_path, "rb") as file:
        return pickle.load(file)


try:
    sms_model = load_sms_model()
except Exception as error:
    sms_model = None
    st.error(f"SMS model loading error: {error}")


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛡️ ScamShield AI")
    st.caption("Website & SMS Security")

    st.divider()

    # Navigation

    st.subheader("📌 Navigation")

    selected_page = st.radio(
        "Choose a page",
        ["Scanner", "Dashboard"],
        index=(
            0 if st.session_state.selected_page == "Scanner"
            else 1
        ),
        key="page_navigation"
    )

    st.session_state.selected_page = selected_page

    st.divider()

    # Scan History

    st.subheader("🕘 Scan History")

    history = st.session_state.scan_history

    if not history:

        st.info(
            "No scans yet. Scan a website or SMS "
            "to see your history here."
        )

    else:

        st.metric(
            "Total Scans",
            len(history)
        )

        selected_filter = st.selectbox(
            "Filter scans",
            ["All", "Website", "SMS"],
            key="sidebar_history_filter"
        )

        if selected_filter == "All":
            filtered_history = history
        else:
            filtered_history = [
                item for item in history
                if item["Type"] == selected_filter
            ]

        for item in filtered_history:

            with st.container(border=True):

                st.caption(item["Date & Time"])

                if item["Type"] == "Website":
                    st.markdown("🌐 **Website**")
                else:
                    st.markdown("📩 **SMS**")

                result = str(item["Result"]).upper()

                if "PHISHING" in result or "SPAM" in result:
                    st.error(result)

                elif "LEGITIMATE" in result or "NORMAL" in result:
                    st.success(result)

                else:
                    st.info(result)

                scanned_item = str(item["Scanned Item"])

                st.text(
                    scanned_item[:150]
                    + ("..." if len(scanned_item) > 150 else "")
                )

                if item["Risk Score (%)"] != "N/A":
                    st.write(
                        f"Risk: {item['Risk Score (%)']}%"
                    )

                if item["Risk Level"] != "N/A":
                    st.write(
                        f"Level: {item['Risk Level']}"
                    )

        st.divider()

        # Download history

        history_df = pd.DataFrame(filtered_history)

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download History",
            data=csv_data,
            file_name="scamshield_scan_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        # Clear history

        if st.button(
            "🗑️ Clear History",
            use_container_width=True
        ):
            st.session_state.scan_history = []
            st.rerun()

    st.divider()

    st.caption(
        "History is saved during the current session."
    )


# ==========================================
# DASHBOARD PAGE
# ==========================================

if selected_page == "Dashboard":

    st.title("📊 ScamShield AI Dashboard")

    st.caption(
        "Overview of your website and SMS security scans"
    )

    history = st.session_state.scan_history

    # Separate website and SMS scans

    website_scans = [
        item for item in history
        if item["Type"] == "Website"
    ]

    sms_scans = [
        item for item in history
        if item["Type"] == "SMS"
    ]

    # Count phishing detections

    phishing_count = sum(
        1 for item in website_scans
        if "PHISHING" in str(item["Result"]).upper()
    )

    # Count spam detections

    spam_count = sum(
        1 for item in sms_scans
        if "SPAM" in str(item["Result"]).upper()
    )

    total_scans = len(history)

    # Dashboard metrics

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric(
            "Total Scans",
            total_scans
        )

    with metric2:
        st.metric(
            "Website Scans",
            len(website_scans)
        )

    with metric3:
        st.metric(
            "Phishing Detected",
            phishing_count
        )

    with metric4:
        st.metric(
            "Spam SMS Detected",
            spam_count
        )

    st.divider()

    # ======================================
    # DASHBOARD CHARTS
    # ======================================

    st.subheader("📈 Scan Analysis")

    chart_col1, chart_col2 = st.columns(2)

    # Website vs SMS chart

    with chart_col1:

        st.markdown("**Website vs SMS Scans**")

        scan_chart_data = pd.DataFrame({
            "Scan Type": ["Website", "SMS"],
            "Total Scans": [
                len(website_scans),
                len(sms_scans)
            ]
        })

        st.bar_chart(
            scan_chart_data.set_index("Scan Type"),
            use_container_width=True
        )

    # Detection summary chart

    with chart_col2:

        st.markdown("**Detection Summary**")

        other_count = max(
            0,
            total_scans - phishing_count - spam_count
        )

        detection_data = pd.DataFrame({
            "Result": [
                "Phishing",
                "Spam SMS",
                "Other / Normal"
            ],
            "Count": [
                phishing_count,
                spam_count,
                other_count
            ]
        })

        st.bar_chart(
            detection_data.set_index("Result"),
            use_container_width=True
        )

    st.divider()

    # ======================================
    # RECENT SCAN HISTORY
    # ======================================

    st.subheader("🕒 Recent Scan History")

    if history:

        recent_scans = history[:10]

        recent_df = pd.DataFrame(recent_scans)

        st.dataframe(
            recent_df,
            use_container_width=True,
            hide_index=True
        )

        dashboard_csv = pd.DataFrame(history).to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="📥 Download Dashboard History",
            data=dashboard_csv,
            file_name="scamshield_dashboard_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No scans available yet. "
            "Scan a website or SMS to see dashboard statistics."
        )

    st.divider()

    st.caption(
        "Dashboard statistics are based on scans in the current session."
    )

    # Stop here so scanner UI does not appear on Dashboard page

    st.stop()


# ==========================================
# SCANNER PAGE - HERO SECTION
# ==========================================

st.html("""
<div class="hero">

    <div class="hero-icon">🛡️</div>

    <div class="hero-title">
        ScamShield <span>AI</span>
    </div>

    <div class="hero-subtitle">
        Intelligent Phishing &amp; SMS Scam Detection
    </div>

    <div class="status">
        <span class="status-dot"></span>
        AI SECURITY SYSTEM ONLINE
    </div>

</div>
""")


# ==========================================
# FEATURE CARDS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:

    st.html("""
    <div class="metric-card">
        <div class="metric-icon">🤖</div>
        <div class="metric-value">AI</div>
        <div class="metric-label">Detection Engine</div>
    </div>
    """)

with col2:

    st.html("""
    <div class="metric-card">
        <div class="metric-icon">🌐</div>
        <div class="metric-value">Website</div>
        <div class="metric-label">Phishing Detection</div>
    </div>
    """)

with col3:

    st.html("""
    <div class="metric-card">
        <div class="metric-icon">📩</div>
        <div class="metric-value">SMS</div>
        <div class="metric-label">Spam Detection</div>
    </div>
    """)


# ==========================================
# WEBSITE SCANNER
# ==========================================

st.html("""
<div class="section-heading">

    <div class="section-tag">
        WEBSITE SECURITY
    </div>

    <h2>Analyze a Website</h2>

    <p>
        Enter a website URL to check its phishing risk.
    </p>

</div>
""")


with st.container(border=True):

    st.html(
        '<div class="input-label">WEBSITE URL</div>'
    )

    with st.form("website_scanner_form"):

        website_url = st.text_input(
            "Website URL",
            placeholder="https://example.com",
            label_visibility="collapsed"
        )

        website_submit = st.form_submit_button(
            "🔎 Scan Website",
            use_container_width=True
        )

    if website_submit:

        if not website_url.strip():

            st.warning("Please enter a website URL.")

        elif scanner is None:

            st.error("Website model could not be loaded.")

        else:

            url = website_url.strip()

            if not url.startswith(("http://", "https://")):
                url = "https://" + url

            try:

                with st.spinner(
                    "Analyzing website security..."
                ):

                    result_data = (
                        scanner.predict_website_with_score(url)
                    )

                result_text = str(
                    result_data["result"]
                )

                result_lower = result_text.lower()

                risk_score = result_data.get(
                    "risk_score"
                )

                risk_level = result_data.get(
                    "risk_level",
                    "Unavailable"
                )

                # Save website scan history

                save_scan_history(
                    scan_type="Website",
                    scanned_item=url,
                    prediction=result_text,
                    risk_score=risk_score,
                    risk_level=risk_level
                )

                st.html("""
                <div class="result-heading">
                    Website Analysis Result
                </div>
                """)

                # Website prediction

                if "phishing" in result_lower:

                    st.error(
                        "⚠️ POTENTIAL PHISHING WEBSITE\n\n"
                        "The model identified this website "
                        "as potentially unsafe."
                    )

                elif "legitimate" in result_lower:

                    st.success(
                        "✓ LEGITIMATE WEBSITE\n\n"
                        "The model classified this website "
                        "as likely legitimate."
                    )

                else:

                    st.info(
                        f"Model result: {result_text}"
                    )

                # ======================================
                # EXPLAINABLE AI
                # ======================================

                st.subheader("🔍 Why This Result?")

                st.caption(
                    "These explanations are based on URL features "
                    "extracted by ScamShield AI. They are indicators, "
                    "not the model's exact internal reasoning."
                )

                explanation_data = scanner.explain_website(url)

                with st.container(border=True):

                    for reason in explanation_data["reasons"]:
                        st.warning(reason)

                    unknown_count = explanation_data.get(
                        "unknown_features",
                        0
                    )

                    st.info(
                        f"{unknown_count} features are currently "
                        "unknown because live domain or webpage "
                        "information is not available."
                    )

                # ======================================
                # WEBSITE RISK SCORE
                # ======================================

                st.subheader("Website Risk Score")

                if risk_score is not None:

                    score_col1, score_col2 = st.columns(2)

                    # Phishing risk percentage

                    with score_col1:

                        st.html(
                            f"""
                            <div style="
                                color: #ffffff;
                                padding: 12px 0;
                                margin-top: 8px;
                            ">

                                <div style="
                                    font-size: 18px;
                                    font-weight: 600;
                                    color: #ffffff;
                                    margin-bottom: 12px;
                                ">
                                    Phishing Risk
                                </div>

                                <div style="
                                    font-size: 48px;
                                    font-weight: 800;
                                    color: #ffffff;
                                    line-height: 1.2;
                                ">
                                    {html.escape(str(risk_score))}%
                                </div>

                            </div>
                            """
                        )

                    # Color-coded risk level

                    with score_col2:

                        risk_colors = {
                            "High": "#dc2626",
                            "Medium": "#ea580c",
                            "Low": "#16a34a"
                        }

                        risk_color = risk_colors.get(
                            risk_level,
                            "#64748b"
                        )

                        st.html(
                            f"""
                            <div style="
                                background-color: {risk_color};
                                color: #ffffff;
                                padding: 20px 18px;
                                border-radius: 12px;
                                text-align: center;
                                margin-top: 8px;
                                min-height: 150px;
                                display: flex;
                                flex-direction: column;
                                justify-content: center;
                                box-sizing: border-box;
                            ">

                                <div style="
                                    font-size: 14px;
                                    font-weight: 700;
                                    color: #ffffff;
                                ">
                                    RISK LEVEL
                                </div>

                                <div style="
                                    font-size: 30px;
                                    font-weight: 800;
                                    color: #ffffff;
                                    margin-top: 8px;
                                ">
                                    {html.escape(str(risk_level).upper())}
                                </div>

                            </div>
                            """
                        )

                    # Progress bar

                    st.progress(
                        min(max(float(risk_score), 0), 100) / 100
                    )

                    # Risk message

                    if risk_level == "High":

                        st.warning(
                            "High model-estimated phishing risk. "
                            "Avoid entering personal information."
                        )

                    elif risk_level == "Medium":

                        st.warning(
                            "Medium model-estimated phishing risk. "
                            "Verify the website before using it."
                        )

                    else:

                        st.info(
                            "Low model-estimated phishing risk. "
                            "This does not guarantee the website is safe."
                        )

                else:

                    st.info(
                        "Risk score is unavailable because "
                        "the model does not provide probabilities."
                    )

                # ======================================
                # WEBSITE SAFETY TIPS
                # ======================================

                st.subheader("🛡️ Website Safety Tips")

                if "phishing" in result_lower:

                    st.warning(
                        "This website was classified as "
                        "potentially suspicious."
                    )

                    st.markdown("""
                    - Do not enter your password or personal information.
                    - Avoid making payments on this website.
                    - Do not download unknown files.
                    - Open the official website by typing its address yourself.
                    - Verify links received in messages through another channel.
                    """)

                elif "legitimate" in result_lower:

                    st.info(
                        "The model classified this website as "
                        "likely legitimate, but this is not a guarantee."
                    )

                    st.markdown("""
                    - Check the website address carefully.
                    - Make sure the domain name is spelled correctly.
                    - Do not share OTPs or passwords through forms you do not trust.
                    - Be careful with unexpected payment requests.
                    """)

                else:

                    st.markdown("""
                    - Verify the website address.
                    - Do not share passwords or OTPs.
                    - Avoid suspicious downloads and payment requests.
                    """)

                # Scanned URL

                st.markdown("**Scanned URL:**")

                st.code(
                    url,
                    language=None
                )

                st.caption(
                    "Risk score is based on the model's estimated "
                    "phishing probability, not a guarantee of safety. "
                    "This scanner analyzes URL features and does not "
                    "verify the live website."
                )

            except Exception as error:

                st.error(
                    f"Website analysis failed: {error}"
                )


# ==========================================
# SMS SCAM DETECTION
# ==========================================

st.html("""
<div class="section-heading">

    <div class="section-tag">
        MESSAGE SECURITY
    </div>

    <h2>Analyze an SMS Message</h2>

    <p>
        Check whether a text message looks like spam.
    </p>

</div>
""")


with st.container(border=True):

    st.html(
        '<div class="input-label">SMS MESSAGE</div>'
    )

    with st.form("sms_scanner_form"):

        sms_message = st.text_area(
            "SMS Message",
            placeholder="Paste your SMS message here...",
            height=150,
            label_visibility="collapsed"
        )

        sms_submit = st.form_submit_button(
            "📩 Check SMS",
            use_container_width=True
        )

    if sms_submit:

        if not sms_message.strip():

            st.warning("Please enter an SMS message.")

        elif sms_model is None:

            st.error("SMS model could not be loaded.")

        else:

            try:

                clean_sms = sms_message.strip()

                with st.spinner(
                    "Analyzing SMS message..."
                ):

                    prediction = str(
                        sms_model.predict([clean_sms])[0]
                    ).strip().lower()

                # SMS result and history

                if prediction == "spam":

                    sms_result = "SPAM"
                    sms_level = "High"

                elif prediction == "ham":

                    sms_result = "NORMAL"
                    sms_level = "Low"

                else:

                    sms_result = prediction.upper()
                    sms_level = "Unknown"

                save_scan_history(
                    scan_type="SMS",
                    scanned_item=clean_sms,
                    prediction=sms_result,
                    risk_level=sms_level
                )

                st.html("""
                <div class="result-heading">
                    SMS Analysis Result
                </div>
                """)

                # SMS prediction

                if prediction == "spam":

                    st.error(
                        "⚠️ POTENTIAL SPAM MESSAGE\n\n"
                        "This message was classified "
                        "as spam by the AI model."
                    )

                elif prediction == "ham":

                    st.success(
                        "✓ NORMAL MESSAGE\n\n"
                        "This message was classified "
                        "as normal by the AI model."
                    )

                else:

                    st.info(
                        f"Model prediction: {prediction}"
                    )

                # SMS safety tips

                st.subheader("📩 SMS Safety Tips")

                if prediction == "spam":

                    st.warning(
                        "This message was classified as spam."
                    )

                    st.markdown("""
                    - Do not click links in this message.
                    - Do not reply with personal information.
                    - Never share your password or OTP.
                    - Do not send money based on an unexpected message.
                    - Block or report the sender if appropriate.
                    """)

                elif prediction == "ham":

                    st.info(
                        "The model classified this message as normal. "
                        "Still verify unexpected requests."
                    )

                    st.markdown("""
                    - Check who sent the message.
                    - Be careful with links from unknown senders.
                    - Never share OTPs or passwords in a message.
                    - Verify payment or account requests independently.
                    """)

                else:

                    st.warning(
                        "The model could not classify this message clearly."
                    )

                    st.markdown("""
                    - Be careful with unexpected links.
                    - Do not share passwords or OTPs.
                    - Verify the sender before taking action.
                    """)

                st.caption(
                    "AI predictions may be incorrect. "
                    "A normal result does not guarantee that "
                    "a message is safe."
                )

            except Exception as error:

                st.error(
                    f"SMS analysis failed: {error}"
                )


# ==========================================
# FOOTER
# ==========================================

st.html("""
<div class="footer">

    <div class="footer-brand">
        🛡️ ScamShield AI
    </div>

    <div>
        AI-powered website and SMS scam detection
    </div>

    <div class="footer-small">
        Built for educational and cybersecurity awareness purposes.
    </div>

</div>
""")
