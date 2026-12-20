
import streamlit as st
import pandas as pd
import pickle
import os
import re
import json
import html
from datetime import datetime
from predict import (
    ScamShieldPredictor, explain_sms, looks_like_url, normalize_url
)

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ScamShield AI",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==================================================
# 2. HTML HELPER
# ==================================================

def render_html(content):
    """Render HTML using Streamlit's HTML renderer."""
    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)


# ==================================================
# 3. LOAD MODELS INDEPENDENTLY
# ==================================================

@st.cache_resource
def load_website_scanner():
    return ScamShieldPredictor()


@st.cache_resource
def load_sms_model():
    model_path = os.path.join(
        BASE_DIR, "models", "sms_model.pkl"
    )

    with open(model_path, "rb") as file:
        return pickle.load(file)


try:
    scanner = load_website_scanner()
    website_error = None
except Exception as e:
    scanner = None
    website_error = str(e)


try:
    sms_model = load_sms_model()
    sms_error = None
except Exception as e:
    sms_model = None
    sms_error = str(e)


# ==================================================
# 3B. HISTORY STORAGE + INPUT CHECKS
# ==================================================

HISTORY_FILE = os.path.join(BASE_DIR, "data", "scan_history.json")


def load_history():
    """Read saved scan history so it survives refresh and restart."""
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def save_history(history):
    """Save scan history to a JSON file inside the data folder."""
    try:
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        temp_file = HISTORY_FILE + ".tmp"

        with open(temp_file, "w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=2)

        os.replace(temp_file, HISTORY_FILE)
    except OSError:
        pass


# ==================================================
# 4. SESSION STATE
# ==================================================

if "main_navigation" not in st.session_state:
    st.session_state.main_navigation = "Home"

if "scan_history" not in st.session_state:
    st.session_state.scan_history = load_history()

if "last_website_result" not in st.session_state:
    st.session_state.last_website_result = None

if "last_sms_result" not in st.session_state:
    st.session_state.last_sms_result = None


def go_to_page(page):
    st.session_state.main_navigation = page


# ==================================================
# 5. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 0% 0%, #082b50 0%, transparent 35%),
        radial-gradient(circle at 100% 10%, #27005b 0%, transparent 35%),
        #030817;
    color: #f4f7ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* HEADER */

.brand-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 22px 30px;
    border: 1px solid rgba(0,174,255,0.35);
    border-radius: 22px;
    background: rgba(8,20,48,0.88);
    box-shadow: 0 0 25px rgba(0,120,255,0.12);
    margin-bottom: 25px;
}

.brand-title {
    font-size: 29px;
    font-weight: 800;
    color: white;
    margin: 0;
}

.brand-title span {
    color: #16c8ff;
}

.brand-subtitle {
    color: #a5b7d5;
    font-size: 11px;
    letter-spacing: 3px;
    margin-top: 5px;
}

.online-status {
    color: #00e6a0;
    font-weight: 700;
    font-size: 14px;
}

/* NAVIGATION */

div[role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    padding: 10px;
    border: 1px solid rgba(53,130,220,0.25);
    border-radius: 18px;
    background: rgba(8,19,44,0.85);
}

div[role="radiogroup"] label {
    flex: 1;
    min-width: 120px;
    justify-content: center;
    padding: 13px 15px;
    border: 1px solid #243c68;
    border-radius: 13px;
    background: #0b1833;
    color: #dceaff;
    font-weight: 600;
}

div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(110deg,#008eea,#3125e9);
    border-color: #00d9ff;
    color: white;
}

/* HERO */

.hero {
    text-align: center;
    padding: 75px 25px 65px;
    margin: 35px 0 30px;
    border-radius: 28px;
    border: 1px solid rgba(0,175,255,0.55);
    background:
        radial-gradient(ellipse at center,rgba(0,90,200,0.28),transparent 65%),
        linear-gradient(120deg,#071a3b,#0b1030,#180b42);
    box-shadow: 0 0 25px rgba(0,135,255,0.25);
}

.hero-shield {
    font-size: 65px;
    margin-bottom: 10px;
}

.hero h1 {
    font-size: clamp(38px,5vw,65px);
    font-weight: 800;
    color: white;
    margin: 5px 0 12px;
}

.hero h1 span {
    color: #00c8ff;
}

.hero p {
    font-size: 19px;
    color: #b6c9eb;
}

.hero-status {
    display: inline-block;
    padding: 12px 25px;
    margin-top: 15px;
    border-radius: 30px;
    border: 1px solid #00dba1;
    color: #00e6ad;
    background: rgba(0,220,160,0.08);
    font-size: 13px;
    font-weight: 700;
}

/* CARDS */

.feature-card {
    min-height: 220px;
    padding: 27px;
    border-radius: 20px;
    border: 1px solid rgba(0,155,255,0.45);
    background: linear-gradient(145deg,#0d2146,#080e29);
    box-shadow: 0 0 20px rgba(0,110,255,0.12);
    margin-bottom: 12px;
}

.feature-card h3 {
    color: white;
    font-size: 22px;
}

.feature-card p {
    color: #aebfdf;
    line-height: 1.7;
}

.section-title {
    color: #f5f8ff;
    font-size: 27px;
    font-weight: 750;
    margin: 30px 0 20px;
}

.stat-card {
    padding: 24px;
    border: 1px solid #194a82;
    border-radius: 18px;
    background: linear-gradient(140deg,#0c2145,#090e2a);
    min-height: 125px;
}

.stat-label {
    color: #9fb5d5;
    font-size: 14px;
}

.stat-value {
    color: white;
    font-size: 31px;
    font-weight: 800;
    margin-top: 8px;
}

/* SCANNER */

.scanner-card {
    padding: 28px;
    border: 1px solid rgba(0,170,255,0.45);
    border-radius: 20px;
    background: rgba(8,20,45,0.88);
    margin: 20px 0;
}

.stTextInput input,
.stTextArea textarea {
    background: #081329 !important;
    color: white !important;
    border: 1px solid #31527f !important;
    border-radius: 12px !important;
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    width: 100%;
    min-height: 48px;
    border: 1px solid #168dff;
    border-radius: 12px;
    color: white;
    font-weight: 700;
    background: linear-gradient(100deg,#009be9,#4236ed,#8a22ef);
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border-color: #00e5ff;
    box-shadow: 0 0 18px rgba(0,170,255,0.45);
    color: white;
}


/* READABILITY FIXES */

label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {
    color: #dceaff !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #7f95b8 !important;
}

[data-testid="stForm"] {
    background: rgba(8,20,45,0.88);
    border: 1px solid rgba(0,170,255,0.45);
    border-radius: 20px;
}

[data-testid="stExpander"] details {
    background: rgba(8,20,45,0.88) !important;
    border: 1px solid #31527f !important;
    border-radius: 14px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {
    color: #dceaff !important;
    background: transparent !important;
    fill: #dceaff !important;
}

[data-testid="stCode"],
[data-testid="stCode"] pre,
[data-testid="stCode"] code,
pre, pre code {
    background: #081329 !important;
    color: #e6f1ff !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #9fb5d5 !important;
}


/* ===== NAVIGATION: sticky on top, icon pills, no radio circles ===== */



div[role="radiogroup"] label {
    cursor: pointer;
    transition: all .2s ease;
    box-shadow: 0 0 0 rgba(0,0,0,0);
}

div[role="radiogroup"] label:hover {
    border-color: #16c8ff;
    transform: translateY(-1px);
}

div[role="radiogroup"] label p {
    color: inherit !important;
    font-size: 15px;
    margin: 0;
}

div[role="radiogroup"] label:has(input:checked) {
    box-shadow: 0 0 22px rgba(0,160,255,0.55);
}

/* ===== HEADER LOGO ===== */

.brand-left { display:flex; align-items:center; gap:18px; }
.brand-logo { font-size:48px; filter: drop-shadow(0 0 12px #16c8ff); }

/* ===== RESULT BANNER ===== */

.result-card {
    display: flex;
    align-items: center;
    gap: 30px;
    padding: 28px 32px;
    margin: 22px 0 18px;
    border-radius: 24px;
    background: linear-gradient(135deg,#0b1d42,#080e29);
    border: 2px solid;
}

.result-icon {
    width: 130px; height: 130px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 56px;
    flex-shrink: 0;
}

.gauge {
    width: 130px; height: 130px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}

.gauge-inner {
    width: 100px; height: 100px;
    border-radius: 50%;
    background: #070f27;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
}

.gauge-inner b { font-size: 28px; color: #fff; line-height: 1; }
.gauge-inner small { font-size: 10px; letter-spacing: 2px; color: #9fb5d5; margin-top: 4px; }

.result-title { font-size: 30px; font-weight: 800; margin-bottom: 6px; }
.result-url { color: #7fd8ff; font-size: 15px; word-break: break-all; margin-bottom: 8px; }
.result-sub { color: #b6c9eb; font-size: 16px; line-height: 1.6; }

.mini-card {
    padding: 20px 24px;
    border-radius: 18px;
    background: linear-gradient(140deg,#0c2145,#090e2a);
    border: 1px solid #194a82;
}
.mini-label { color: #9fb5d5; font-size: 13px; letter-spacing: 1px; }
.mini-value { font-size: 30px; font-weight: 800; margin-top: 6px; }

/* ===== TABS, METRICS, ALERTS, PROGRESS (dark theme fixes) ===== */

.stTabs [data-baseweb="tab-list"] { gap: 8px; }

.stTabs [data-baseweb="tab"] {
    background: #0b1833;
    border: 1px solid #243c68;
    border-radius: 12px 12px 0 0;
    padding: 10px 18px;
}

.stTabs [data-baseweb="tab"] p { color: #a5b7d5 !important; font-weight: 600; }

.stTabs [aria-selected="true"] {
    background: linear-gradient(110deg,#008eea,#3125e9);
    border-color: #00d9ff;
}

.stTabs [aria-selected="true"] p { color: #fff !important; }

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * { color: #ffffff !important; }
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] * { color: #9fb5d5 !important; }

div[data-testid="stAlert"] {
    border-radius: 14px;
    border: 1px solid rgba(0,170,255,0.35);
    background: rgba(10,28,60,0.9) !important;
}
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] div { color: #e6f1ff !important; }

div[data-testid="stProgress"] > div > div { background: rgba(255,255,255,0.12) !important; }

.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li { color: #f4f7ff; }

/* FOOTER */



.footer {
    text-align: center;
    padding: 30px 10px;
    margin-top: 45px;
    border-top: 1px solid #203451;
    color: #8298bb;
    font-size: 13px;
}

@media(max-width:768px) {
    .hero {
        padding: 45px 15px;
    }

    .brand-header {
        padding: 16px;
    }

    div[role="radiogroup"] label {
        min-width: 100%;
    }
}

/* =====================================================
   LUXURY THEME  (gold + midnight blue)
===================================================== */

:root {
    --gold: #d9b66b;
    --gold-soft: rgba(217,182,107,0.30);
    --ink: #050c20;
}

header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu, footer {
    display: none !important;
}

.block-container {
    padding-top: 1rem !important;
    max-width: 1400px;
}

/* ---- TOP BAR ---- */

.st-key-topbar,
div:has(> .st-key-topbar) {
    position: sticky;
    top: 0;
    z-index: 1000;
}

.st-key-topbar {
    padding: 10px 18px;
    margin-bottom: 26px;
    border-radius: 22px;
    background: rgba(5,12,32,0.88);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--gold-soft);
    box-shadow: 0 10px 40px rgba(0,0,0,0.55), 0 0 30px rgba(0,120,255,0.10);
}

.st-key-topbar div[data-testid="stHorizontalBlock"] {
    align-items: center;
    gap: 12px;
}

.logo-mini { display:flex; align-items:center; gap:12px; }
.logo-icon { font-size: 34px; filter: drop-shadow(0 0 10px #16c8ff); }
.logo-mini b { color:#fff; font-size:19px; font-weight:800; letter-spacing:.3px; display:block; line-height:1.1; }
.logo-mini b span { color:#16c8ff; }
.logo-mini small { color: var(--gold); font-size:9px; letter-spacing:3px; font-weight:600; }

.st-key-topbar .online-status {
    text-align: right;
    font-size: 13px;
    letter-spacing: 1px;
}

/* nav pills: hide the radio circles for good */
div[role="radiogroup"] label > div:not(:has(p)) {
    display: none !important;
}

.st-key-topbar div[role="radiogroup"] {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    gap: 8px;
    flex-wrap: nowrap;
}

.st-key-topbar div[role="radiogroup"] label {
    min-width: 0;
    padding: 10px 14px;
    border-radius: 14px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    white-space: nowrap;
}

.st-key-topbar div[role="radiogroup"] label p { font-size: 14px; }

.st-key-topbar div[role="radiogroup"] label:hover {
    border-color: var(--gold);
    background: rgba(217,182,107,0.08);
}

.st-key-topbar div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(110deg,#0a84ff,#4b2cf0);
    border-color: var(--gold);
    box-shadow: 0 0 22px rgba(10,132,255,0.55);
}

/* ---- HERO ---- */

.hero {
    border: 1px solid var(--gold-soft);
    box-shadow: 0 25px 70px rgba(0,0,0,0.5), 0 0 45px rgba(0,120,255,0.18);
    margin-top: 10px;
}

.hero h1 {
    letter-spacing: -1.5px;
    background: linear-gradient(90deg,#ffffff 30%,#9fe3ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero h1 span {
    background: linear-gradient(90deg,#16c8ff,#8a6bff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p { letter-spacing: .5px; }

.hero-status {
    letter-spacing: 2px;
    box-shadow: 0 0 20px rgba(0,230,173,0.18);
}

/* ---- CARDS ---- */

.feature-card,
.stat-card,
.mini-card,
.scanner-card {
    background: linear-gradient(145deg, rgba(16,36,76,0.85), rgba(7,12,34,0.92));
    border: 1px solid var(--gold-soft);
    box-shadow: 0 12px 35px rgba(0,0,0,0.35);
    transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}

.feature-card:hover,
.stat-card:hover {
    transform: translateY(-4px);
    border-color: var(--gold);
    box-shadow: 0 18px 45px rgba(0,0,0,0.5), 0 0 28px rgba(217,182,107,0.18);
}

.feature-card h3 { letter-spacing: .3px; }

.section-title::after {
    content: "";
    display: block;
    width: 64px;
    height: 3px;
    margin-top: 10px;
    border-radius: 3px;
    background: linear-gradient(90deg, var(--gold), transparent);
}

.stat-value { background: linear-gradient(90deg,#fff,#9fe3ff); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }

/* ---- FORMS / BUTTONS ---- */

[data-testid="stForm"] {
    background: rgba(8,20,45,0.75);
    border: 1px solid var(--gold-soft);
    box-shadow: 0 12px 35px rgba(0,0,0,0.35);
    padding: 22px;
}

.stTextInput input,
.stTextArea textarea {
    border: 1px solid rgba(217,182,107,0.35) !important;
    padding: 14px !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 2px rgba(217,182,107,0.25) !important;
}

.stButton > button,
.stFormSubmitButton > button {
    border: 1px solid rgba(217,182,107,0.45);
    box-shadow: 0 8px 24px rgba(40,60,240,0.35);
    transition: transform .2s ease, box-shadow .2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    transform: translateY(-2px);
    border-color: var(--gold);
    box-shadow: 0 12px 30px rgba(40,60,240,0.5), 0 0 18px rgba(217,182,107,0.3);
}

.stTabs [aria-selected="true"] { border-color: var(--gold); }

h1 { letter-spacing: -.5px; }

.footer { border-top: 1px solid var(--gold-soft); }

@media (max-width: 900px) {
    .st-key-topbar div[role="radiogroup"] { flex-wrap: wrap; }
    .st-key-topbar div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
}

/* ===== NO-EMOJI ICONS (pure CSS) ===== */

.logo-shield, .shield-big {
    position: relative;
    background: linear-gradient(160deg,#5fd4ff,#2f5bff 60%,#6a3df0);
    clip-path: polygon(50% 0%,100% 13%,100% 55%,50% 100%,0% 55%,0% 13%);
}

.logo-shield { width: 30px; height: 36px; flex-shrink: 0; }

.logo-shield::after, .shield-big::after {
    content: "";
    position: absolute;
    inset: 11% 13% 17% 13%;
    background: #060d24;
    clip-path: polygon(50% 0%,100% 13%,100% 55%,50% 100%,0% 55%,0% 13%);
}

.logo-shield::before, .shield-big::before {
    content: "";
    position: absolute;
    z-index: 2;
    left: 50%; top: 30%;
    width: 22%; height: 11%;
    border-left: 3px solid #d9b66b;
    border-bottom: 3px solid #d9b66b;
    transform: translateX(-50%) rotate(-45deg);
    height: 18%;
    width: 36%;
    top: 34%;
}

.hero-shield { filter: drop-shadow(0 0 22px rgba(22,200,255,0.55)); margin-bottom: 18px; }
.shield-big { width: 78px; height: 92px; margin: 0 auto; }

.logo-icon { display: none; }
.logo-mini { white-space: nowrap; }
.logo-mini small { display: block; white-space: nowrap; margin-top: 3px; }

.dot {
    display: inline-block;
    width: 8px; height: 8px;
    margin-right: 9px;
    border-radius: 50%;
    background: #00e6a0;
    box-shadow: 0 0 10px #00e6a0;
    vertical-align: middle;
}

.card-index {
    color: var(--gold);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 4px;
    margin-bottom: 14px;
}

.result-icon { font-size: 60px; font-weight: 300; font-family: Inter, sans-serif; }

/* ===== NAV BUTTONS ===== */

.st-key-topbar .stButton > button {
    min-height: 46px;
    padding: 6px 10px;
    border-radius: 14px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    color: #cfe0f7;
    box-shadow: none;
    font-weight: 600;
    font-size: 14px;
    white-space: nowrap;
}

.st-key-topbar .stButton > button:hover {
    transform: none;
    border-color: var(--gold);
    background: rgba(217,182,107,0.09);
    color: #fff;
    box-shadow: none;
}

.st-key-topbar .stButton > button[kind="primary"],
.st-key-topbar .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(110deg,#0a84ff,#4b2cf0);
    border: 1px solid var(--gold);
    color: #fff;
    box-shadow: 0 0 22px rgba(10,132,255,0.5);
}

.st-key-topbar .stButton > button p { color: inherit !important; margin: 0; }

/* ===== HERO: compact luxury ===== */

.hero {
    padding: 40px 25px 36px;
    margin: 6px 0 26px;
    border-radius: 24px;
    border: 1px solid rgba(217,182,107,0.38);
    background:
        radial-gradient(ellipse at 50% 0%, rgba(217,182,107,0.12), transparent 55%),
        radial-gradient(ellipse at center, rgba(0,90,200,0.26), transparent 70%),
        linear-gradient(120deg,#071a3b,#0a0f2e,#170a3d);
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.08),
        0 22px 60px rgba(0,0,0,0.5),
        0 0 40px rgba(0,120,255,0.15);
}

.hero-shield { margin-bottom: 10px; }
.shield-big { width: 54px; height: 64px; }

.hero h1 {
    font-size: clamp(32px, 4vw, 50px);
    margin: 4px 0 0;
    letter-spacing: -1px;
}

.hero h1::after {
    content: "";
    display: block;
    width: 80px;
    height: 2px;
    margin: 14px auto 0;
    background: linear-gradient(90deg, transparent, #d9b66b, transparent);
}

.hero p {
    font-size: 14px;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #b9c9e6;
    margin: 14px 0 0;
}

.hero-status {
    margin-top: 20px;
    padding: 8px 20px;
    font-size: 11px;
    letter-spacing: 3px;
}

@media (max-width: 768px) {
    .hero { padding: 30px 14px 28px; }
    .hero h1 { font-size: 30px; }
    .hero p { font-size: 11px; letter-spacing: 2px; }
}

/* nav buttons: never cut the label */
.st-key-topbar .stButton > button {
    padding: 6px 8px;
    font-size: 13.5px;
    overflow: visible;
}
.st-key-topbar .stButton > button p {
    overflow: visible;
    text-overflow: clip;
}

/* nav labels: show the full text, never "..." */
.st-key-topbar .stButton > button [data-testid="stMarkdownContainer"],
.st-key-topbar .stButton > button [data-testid="stMarkdownContainer"] p {
    overflow: visible !important;
    text-overflow: clip !important;
    white-space: nowrap !important;
}

.st-key-topbar .stButton > button > div {
    overflow: visible !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 6. HEADER
# ==================================================




# ==================================================
# 7. NAVIGATION
# ==================================================

pages = [
    "Home",
    "Dashboard",
    "Website Scanner",
    "SMS Scanner",
    "Bulk Scan",
    "Insights",
    "Scan History"
]

# Shorter names on the buttons so seven items fit in one row
NAV_LABELS = {
    "Website Scanner": "Website",
    "SMS Scanner": "SMS",
    "Scan History": "History"
}

NAV_ICONS = {
    "Home": ":material/home:",
    "Dashboard": ":material/dashboard:",
    "Website Scanner": ":material/language:",
    "SMS Scanner": ":material/sms:",
    "Bulk Scan": ":material/upload_file:",
    "Insights": ":material/analytics:",
    "Scan History": ":material/history:"
}

try:
    topbar = st.container(key="topbar")
except TypeError:
    topbar = st.container()

with topbar:

    c_logo, c_nav, c_status = st.columns([2.0, 9.4, 1.1])

    with c_logo:
        render_html(
            '<div class="logo-mini"><div class="logo-shield"></div>'
            '<div><b>ScamShield <span>AI</span></b>'
            '<small>CYBER SECURITY</small></div></div>'
        )

    with c_nav:
        # wider column for longer names so no label gets cut off
        nav_cols = st.columns(
            [len(NAV_LABELS.get(p, p)) + 8 for p in pages]
        )

        for col, p in zip(nav_cols, pages):
            with col:
                st.button(
                    NAV_LABELS.get(p, p),
                    key=f"nav_{p}",
                    icon=NAV_ICONS[p],
                    type=(
                        "primary"
                        if st.session_state.main_navigation == p
                        else "secondary"
                    ),
                    on_click=go_to_page,
                    args=(p,)
                )

    with c_status:
        render_html(
            '<div class="online-status"><span class="dot"></span>ONLINE</div>'
        )

page = st.session_state.main_navigation


# ==================================================
# 8. HELPER FUNCTIONS
# ==================================================

@st.cache_data
def load_sms_data():
    path = os.path.join(BASE_DIR, "data", "clean.csv")

    if not os.path.exists(path):
        return None

    df = pd.read_csv(path)
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["ham", "spam"])].copy()
    df["message"] = df["message"].astype(str)
    df["message_length"] = df["message"].str.len()

    return df


@st.cache_data
def load_website_data():
    folder = os.path.join(BASE_DIR, "data", "processed")

    for name in ("clean_phishing.csv", "cleaned_phishing_dataset.csv"):
        path = os.path.join(folder, name)

        if os.path.exists(path):
            df = pd.read_csv(path)
            df["Website_Type"] = df["Result"].map(
                {1: "Legitimate", -1: "Phishing"}
            )
            return df.dropna(subset=["Website_Type"])

    return None


def load_metrics(filename):
    path = os.path.join(BASE_DIR, "models", filename)

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def add_history(
    scan_type,
    item,
    result,
    risk_score=None,
    risk_level=None
):
    st.session_state.scan_history.insert(0, {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Type": scan_type,
        "Scanned Item": item,
        "Result": result,
        "Risk Score": (
            risk_score if risk_score is not None else "N/A"
        ),
        "Risk Level": (
            risk_level if risk_level is not None else "N/A"
        )
    })

    save_history(st.session_state.scan_history)


def add_history_many(rows):
    """Add several scans at once and save the file only one time."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_items = [{
        "Date": now,
        "Type": row["Type"],
        "Scanned Item": row["Item"],
        "Result": row["Result"],
        "Risk Score": row.get("Risk Score", "N/A"),
        "Risk Level": row.get("Risk Level", "N/A")
    } for row in rows]

    st.session_state.scan_history = new_items + st.session_state.scan_history
    save_history(st.session_state.scan_history)


def collect_items(uploaded_file, pasted_text, column):
    """Read items from an uploaded CSV and/or pasted lines (max 500)."""
    items = []

    if uploaded_file is not None:
        frame = None

        for encoding in ("utf-8", "latin-1"):
            try:
                uploaded_file.seek(0)
                frame = pd.read_csv(uploaded_file, encoding=encoding)
                break
            except Exception:
                frame = None

        if frame is not None and len(frame.columns) > 0:
            names = {str(c).strip().lower(): c for c in frame.columns}
            chosen = names.get(column, frame.columns[0])
            items += frame[chosen].dropna().astype(str).str.strip().tolist()

    if pasted_text:
        items += [
            line.strip() for line in pasted_text.splitlines()
            if line.strip()
        ]

    items = list(dict.fromkeys(item for item in items if item))

    return items[:500], len(items) > 500


def get_website_result(url):

    output = scanner.predict_website_with_score(url)

    if isinstance(output, dict):
        result = str(output.get("result", "Unknown"))
        risk_score = output.get("risk_score", 0)
        risk_level = output.get("risk_level", "Unknown")
    else:
        result = str(output)
        risk_score = 0
        risk_level = "Unknown"

    try:
        risk_score = float(risk_score)
    except (ValueError, TypeError):
        risk_score = 0

    extra = output if isinstance(output, dict) else {}

    return {
        "url": url,
        "result": result,
        "risk_score": risk_score,
        "risk_level": str(risk_level),
        "model_risk": extra.get("model_risk"),
        "rule_risk": extra.get("rule_risk"),
        "trusted_domain": extra.get("trusted_domain", False)
    }


def get_website_reasons(url):

    reasons = []

    if scanner is not None and hasattr(scanner, "explain_website"):
        try:
            explanation = scanner.explain_website(url)
            reasons = explanation.get("reasons", [])
        except Exception:
            reasons = []

    # Fallback explanations if predict.py has no explain_website method
    if not reasons:

        if "@" in url:
            reasons.append(
                "The URL contains an @ symbol. "
                "Check the destination carefully."
            )

        if url.lower().startswith("http://"):
            reasons.append(
                "The URL does not use HTTPS encryption."
            )

        if len(url) > 75:
            reasons.append(
                "The URL is relatively long. "
                "Check the domain spelling carefully."
            )

        if "-" in url:
            reasons.append(
                "The URL contains a hyphen. "
                "This alone does not mean it is unsafe."
            )

        if not reasons:
            reasons.append(
                "The model uses extracted URL features and "
                "patterns learned from its training dataset."
            )

    return reasons


def result_banner(accent, icon, title, subtitle, detail="", score=None,
                  gauge_label="RISK"):
    """Big colourful result card shown at the top of a scan report."""
    if score is not None:
        left = (
            f'<div class="gauge" style="background:conic-gradient('
            f'{accent} {score * 3.6:.1f}deg, rgba(255,255,255,0.12) 0deg);">'
            f'<div class="gauge-inner"><b>{score:.0f}%</b>'
            f'<small>{gauge_label}</small></div></div>'
        )
    else:
        left = (
            f'<div class="result-icon" style="background:{accent}22;'
            f'border:3px solid {accent};">{icon}</div>'
        )

    render_html(
        f'<div class="result-card" style="border-color:{accent};'
        f'box-shadow:0 0 30px {accent}44;">'
        f'{left}<div>'
        f'<div class="result-title" style="color:{accent};">{title}</div>'
        f'{detail}'
        f'<div class="result-sub">{subtitle}</div>'
        f'</div></div>'
    )


def mini_card(label, value, color="#ffffff"):
    render_html(
        f'<div class="mini-card"><div class="mini-label">{label}</div>'
        f'<div class="mini-value" style="color:{color};">{value}</div></div>'
    )


# ==================================================
# 9. WEBSITE RESULT DISPLAY
# ==================================================

def show_website_result(data):

    result = data["result"]
    score = data["risk_score"]
    level = data["risk_level"]

    is_phishing = any(
        word in result.lower()
        for word in ["phishing", "malicious", "suspicious"]
    )

    is_legitimate = any(
        word in result.lower()
        for word in ["legitimate", "safe"]
    )

    if is_phishing:
        accent, icon = "#ff4d6d", "!"
        title = "Potential Phishing Website"
        subtitle = (
            "This URL shows patterns often seen in phishing sites. "
            "Do not enter passwords, OTP or banking details."
        )
    elif is_legitimate:
        accent, icon = "#00e6a0", "✓"
        title = "Looks Legitimate"
        subtitle = (
            "The model classified this URL as legitimate. "
            "This does not guarantee the website is safe."
        )
    else:
        accent, icon = "#ffb020", "?"
        title = f"Result: {html.escape(result)}"
        subtitle = "The model returned an unexpected result."

    safe_url = html.escape(data["url"])

    result_banner(
        accent, icon, title, subtitle,
        detail=f'<div class="result-url">{safe_url}</div>',
        score=score
    )

    level_color = {
        "High": "#ff4d6d",
        "Medium": "#ffb020",
        "Low": "#00e6a0"
    }.get(level, "#16c8ff")

    c1, c2, c3 = st.columns(3)

    with c1:
        mini_card("RISK SCORE", f"{score:.1f}%", accent)

    with c2:
        mini_card("RISK LEVEL", html.escape(level), level_color)

    with c3:
        mini_card(
            "DETECTION",
            "Phishing" if is_phishing else (
                "Legitimate" if is_legitimate else "Other"
            ),
            accent
        )

    st.write("")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview",
        "Risk Level",
        "Why This Result?",
        "Safety Tips",
        "Full Report"
    ])

    with tab1:

        st.subheader("Detection Summary")

        if is_phishing:
            st.warning(
                "The model identified suspicious characteristics "
                "in this website URL."
            )

        elif is_legitimate:
            st.info(
                "The model classified this URL as legitimate. "
                "This does not guarantee website safety."
            )

        else:
            st.info("Model output: " + result)

    with tab2:

        st.subheader("Risk Assessment")

        if score >= 70:
            st.error("High estimated risk")

        elif score >= 40:
            st.warning("Medium estimated risk")

        else:
            st.success("Low estimated risk")

        st.write(f"Combined risk score: **{score:.1f}%**")

        if data.get("trusted_domain"):
            st.write("This domain is on the trusted website list.")

        elif data.get("model_risk") is not None:
            b1, b2 = st.columns(2)

            with b1:
                mini_card("AI MODEL RISK", f"{data['model_risk']:.1f}%")
            with b2:
                mini_card("RULE-BASED RED FLAGS", f"{data['rule_risk']} points")

            st.write("")

        st.caption(
            "The score combines the AI model with rule-based red flags. "
            "It is an estimate, not a guarantee of website safety."
        )

    with tab3:

        st.subheader("Why did the model give this result?")

        reasons = get_website_reasons(data["url"])

        for reason in reasons:
            st.info(reason)

        st.caption(
            "These indicators explain some URL characteristics. "
            "They do not reveal every internal model decision."
        )

    with tab4:

        st.subheader("Website Safety Tips")

        tips = [
            "Check the website domain spelling carefully.",
            "Avoid entering passwords on suspicious websites.",
            "Never share OTP codes or banking information.",
            "Be careful with links from unknown messages.",
            "HTTPS alone does not prove a website is trustworthy."
        ]

        for tip in tips:
            st.write("• " + tip)

    with tab5:

        st.subheader("Complete Scan Information")

        report = pd.DataFrame([{
            "Website URL": data["url"],
            "Model Result": result,
            "Risk Score": score,
            "Risk Level": level,
            "Scan Date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }])

        st.dataframe(
            report,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Website Report",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="website_scan_report.csv",
            mime="text/csv"
        )


# ==================================================
# 10. SMS RESULT DISPLAY
# ==================================================

def show_sms_result(data):

    st.markdown("## SMS Scan Report")

    result = str(data["result"]).lower()
    is_spam = "spam" in result
    is_ham = "ham" in result or "normal" in result

    spam_prob = data.get("spam_probability")

    if is_spam:
        result_banner(
            "#ff4d6d", "!", "Spam Message Detected",
            "This message looks like spam. Do not click links or reply.",
            score=spam_prob, gauge_label="SPAM"
        )

    elif is_ham:
        result_banner(
            "#00e6a0", "✓", "Normal Message",
            "The model classified this message as normal (ham).",
            score=spam_prob, gauge_label="SPAM"
        )

    else:
        result_banner(
            "#ffb020", "?",
            "Result: " + html.escape(str(data["result"])),
            "The model returned an unexpected result."
        )

    tab1, tab2, tab3 = st.tabs([
        "Overview",
        "Why This Result?",
        "Safety Tips"
    ])

    with tab1:

        st.subheader("Detection Summary")

        st.write("**Message:**")
        st.code(data["message"])

        st.write("**Classification:**", data["result"])

        if is_spam:
            st.warning(
                "The AI model classified "
                "this message as spam."
            )
        elif is_ham:
            st.success(
                "The model classified this message as normal (ham)."
            )

    with tab2:

        st.subheader("Why This Result?")

        top_words = data.get("top_words") or []
        safe_words = data.get("safe_words") or []

        if is_spam and top_words:
            st.info(
                "These words and phrases in your message pushed the "
                "AI model toward spam. Longer bars mean more influence."
            )

            st.bar_chart(
                pd.DataFrame(top_words)
                .rename(columns={"weight": "Influence"})
                .set_index("word"),
                color="#ff4d6d"
            )

        elif is_ham and safe_words:
            st.info(
                "These words made the AI model lean toward a normal message."
            )

            st.write(", ".join(w["word"] for w in safe_words))

        elif is_spam:
            st.info(
                "The model found patterns associated with spam, such as "
                "prize claims or urgent requests."
            )

        else:
            st.info(
                "The model found patterns more common in normal messages."
            )

        st.caption(
            "Word influence comes from the trained model for this "
            "specific message."
        )

    with tab3:

        st.subheader("SMS Safety Tips")

        tips = [
            "Do not open unknown links.",
            "Never share your OTP or password.",
            "Do not trust unexpected prize claims.",
            "Verify messages with the official organisation.",
            "Avoid replying to suspicious messages."
        ]

        for tip in tips:
            st.write("• " + tip)


# ==================================================
# 11. HOME PAGE
# ==================================================

if page == "Home":

    render_html("""
    <div class="hero">
        <div class="hero-shield"><div class="shield-big"></div></div>
        <h1>ScamShield <span>AI</span></h1>
        <p>Intelligent Phishing & SMS Scam Detection</p>
        <div class="hero-status">
            <span class="dot"></span>AI SECURITY SYSTEM ONLINE
        </div>
    </div>
    """)

    st.markdown(
        '<div class="section-title">Explore Security Tools</div>',
        unsafe_allow_html=True
    )

    col0, col1, col2 = st.columns(3)

    with col0:

        render_html("""
        <div class="feature-card">
            <div class="card-index">01</div>
            <h3>AI Detection Engine</h3>
            <p>
                Powered by AI models trained on
                phishing websites and spam SMS datasets.
            </p>
            <p style="color:#12caff;font-weight:700;">
                AI DETECTION
            </p>
        </div>
        """)

        st.button(
            "Open Dashboard →",
            key="home_dashboard",
            on_click=go_to_page,
            args=("Dashboard",)
        )

    with col1:

        render_html("""
        <div class="feature-card">
            <div class="card-index">02</div>
            <h3>Website Security</h3>
            <p>
                Analyze website URLs and identify potentially
                suspicious websites before interacting with them.
            </p>
            <p style="color:#12caff;font-weight:700;">
                PHISHING DETECTION
            </p>
        </div>
        """)

        st.button(
            "Open Website Scanner →",
            key="home_website",
            on_click=go_to_page,
            args=("Website Scanner",)
        )

    with col2:

        render_html("""
        <div class="feature-card">
            <div class="card-index">03</div>
            <h3>SMS Security</h3>
            <p>
                Analyze text messages and identify potential
                spam messages using AI.
            </p>
            <p style="color:#12caff;font-weight:700;">
                SPAM DETECTION
            </p>
        </div>
        """)

        st.button(
            "Open SMS Scanner →",
            key="home_sms",
            on_click=go_to_page,
            args=("SMS Scanner",)
        )

    st.markdown(
        '<div class="section-title">Platform Highlights</div>',
        unsafe_allow_html=True
    )

    total = len(st.session_state.scan_history)

    stats = st.columns(3)

    values = [
        ("AI Engine", "Active"),
        ("Detection Types", "02"),
        ("Total Scans", str(total))
    ]

    for col, (label, value) in zip(stats, values):

        with col:

            render_html(f"""
            <div class="stat-card">
                <div class="stat-label">{label}</div>
                <div class="stat-value">{value}</div>
            </div>
            """)

    # Model loading information
    with st.expander("Model Loading Information"):

        if scanner is not None:
            st.success("Website model loaded successfully.")
        else:
            st.error("Website model could not be loaded.")
            st.code(website_error or "Unknown error")

        if sms_model is not None:
            st.success("SMS model loaded successfully.")
        else:
            st.error("SMS model could not be loaded.")
            st.code(sms_error or "Unknown error")


# ==================================================
# 12. DASHBOARD
# ==================================================

elif page == "Dashboard":

    st.title("Security Dashboard")

    st.write(
        "Overview of your ScamShield AI scanning activity."
    )

    history = st.session_state.scan_history

    total = len(history)

    website_total = sum(
        item["Type"] == "Website" for item in history
    )

    sms_total = sum(
        item["Type"] == "SMS" for item in history
    )

    suspicious_total = sum(
        any(
            word in str(item["Result"]).lower()
            for word in [
                "spam", "phishing", "malicious", "suspicious"
            ]
        )
        for item in history
    )

    columns = st.columns(4)

    metrics = [
        ("Total Scans", total),
        ("Website Scans", website_total),
        ("SMS Scans", sms_total),
        ("Suspicious Results", suspicious_total)
    ]

    for col, (label, value) in zip(columns, metrics):

        with col:

            render_html(f"""
            <div class="stat-card">
                <div class="stat-label">{label}</div>
                <div class="stat-value">{value}</div>
            </div>
            """)

    st.markdown("### Scan Activity")

    if history:

        df = pd.DataFrame(history)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        chart_data = pd.DataFrame({
            "Scan Type": ["Website", "SMS"],
            "Total": [website_total, sms_total]
        })

        st.bar_chart(
            chart_data.set_index("Scan Type")
        )

        st.markdown("### Activity Breakdown")

        left, right = st.columns(2)

        with left:
            st.markdown("**Scans per day**")

            per_day = (
                df["Date"].astype(str).str[:10]
                .value_counts().sort_index()
            )

            st.bar_chart(
                per_day.rename("Scans").to_frame(),
                color="#16c8ff"
            )

        with right:
            st.markdown("**Results**")

            st.bar_chart(
                df["Result"].astype(str).str.title()
                .value_counts().rename("Scans").to_frame(),
                color="#d9b66b"
            )

        site_levels = df.loc[df["Type"] == "Website", "Risk Level"]
        site_levels = site_levels[site_levels.isin(["Low", "Medium", "High"])]

        if len(site_levels):
            st.markdown("**Website risk levels**")

            levels = (
                site_levels.value_counts()
                .reindex(["Low", "Medium", "High"], fill_value=0)
            )

            st.bar_chart(
                levels.rename("Websites").to_frame(),
                color="#ff4d6d"
            )

    else:

        st.info(
            "No scan activity yet. Start by scanning a website or SMS."
        )


# ==================================================
# 13. WEBSITE SCANNER
# ==================================================

elif page == "Website Scanner":

    st.title("Website Security Scanner")

    st.write(
        "Analyze a website URL for potential phishing indicators."
    )

    with st.form("website_scan_form"):

        url = st.text_input(
            "Website URL",
            placeholder="https://example.com"
        )

        scan_website = st.form_submit_button(
            "Scan Website",
            icon=":material/search:"
        )

    if scan_website:

        if not url.strip():

            st.warning("Please enter a website URL.")

        elif not looks_like_url(url):

            st.session_state.last_website_result = None

            st.warning(
                "This looks like a text message, not a website URL. "
                "Please enter a URL here, for example https://example.com. "
                "To check a message, use the SMS Scanner."
            )

            st.button(
                "Open SMS Scanner",
                key="wrong_input_to_sms",
                on_click=go_to_page,
                args=("SMS Scanner",)
            )

        elif scanner is None:

            st.error("Website model could not be loaded.")

            with st.expander("Show actual loading error", expanded=True):
                st.code(website_error or "Unknown error")

        else:

            clean_url = normalize_url(url)

            try:

                with st.spinner("Analyzing website URL..."):

                    data = get_website_result(clean_url)

                    st.session_state.last_website_result = data

                    add_history(
                        "Website",
                        clean_url,
                        data["result"],
                        data["risk_score"],
                        data["risk_level"]
                    )

            except Exception as e:

                st.error(f"Website scanning error: {e}")

    if st.session_state.last_website_result:

        show_website_result(
            st.session_state.last_website_result
        )


# ==================================================
# 14. SMS SCANNER
# ==================================================

elif page == "SMS Scanner":

    st.title("SMS Security Scanner")

    st.write(
        "Check whether a text message looks like spam."
    )

    with st.form("sms_scan_form"):

        message = st.text_area(
            "SMS Message",
            placeholder="Paste your SMS message here...",
            height=180
        )

        scan_sms = st.form_submit_button(
            "Check SMS",
            icon=":material/search:"
        )

    if scan_sms:

        if not message.strip():

            st.warning("Please enter an SMS message.")

        elif looks_like_url(message):

            st.session_state.last_sms_result = None

            st.warning(
                "This looks like a website URL, not an SMS message. "
                "Please enter the message text here. "
                "To check a link, use the Website Scanner."
            )

            st.button(
                "Open Website Scanner",
                key="wrong_input_to_website",
                on_click=go_to_page,
                args=("Website Scanner",)
            )

        elif sms_model is None:

            st.error("SMS model could not be loaded.")

            with st.expander("Show actual loading error", expanded=True):
                st.code(sms_error or "Unknown error")

        else:

            try:

                with st.spinner("Analyzing SMS message..."):

                    prediction = sms_model.predict(
                        [message.strip()]
                    )[0]

                    info = explain_sms(sms_model, message.strip())

                    data = {
                        "message": message.strip(),
                        "result": str(prediction),
                        "spam_probability": info["spam_probability"],
                        "top_words": info["top_words"],
                        "safe_words": info["safe_words"]
                    }

                    st.session_state.last_sms_result = data

                    add_history(
                        "SMS",
                        message.strip(),
                        str(prediction)
                    )

            except Exception as e:

                st.error(f"SMS scanning error: {e}")

    if st.session_state.last_sms_result:

        show_sms_result(
            st.session_state.last_sms_result
        )


# ==================================================
# 14A. BULK SCAN
# ==================================================

elif page == "Bulk Scan":

    st.title("Bulk Scanner")

    st.write(
        "Scan many links or messages at once. Upload a CSV file or paste "
        "one item per line (up to 500 items)."
    )

    def level_of(score):
        return "High" if score >= 70 else "Medium" if score >= 40 else "Low"

    def show_bulk_summary(frame, flagged_words):
        flagged = int(frame["Result"].str.lower().isin(flagged_words).sum())
        skipped = int(frame["Result"].str.startswith("Not a").sum())

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            mini_card("SCANNED", f"{len(frame) - skipped}")
        with c2:
            mini_card("FLAGGED", f"{flagged}", "#ff4d6d")
        with c3:
            mini_card("LOOKS SAFE", f"{len(frame) - skipped - flagged}", "#00e6a0")
        with c4:
            mini_card("SKIPPED", f"{skipped}", "#ffb020")

        st.write("")

    tab_web, tab_sms = st.tabs(["Websites", "SMS Messages"])

    # ---------------- websites ----------------

    with tab_web:

        web_file = st.file_uploader(
            "CSV file with a column named url",
            type=["csv"],
            key="bulk_web_file"
        )

        web_text = st.text_area(
            "Or paste one URL per line",
            height=150,
            key="bulk_web_text",
            placeholder="https://example.com\nhttp://192.168.1.1/login"
        )

        if st.button(
            "Scan All Websites",
            key="bulk_web_go",
            icon=":material/search:"
        ):
            items, truncated = collect_items(web_file, web_text, "url")

            if not items:
                st.warning("Please upload a CSV file or paste some URLs.")

            elif scanner is None:
                st.error("Website model could not be loaded.")

            else:
                rows = []
                progress = st.progress(0.0)

                for index, item in enumerate(items, start=1):

                    if not looks_like_url(item):
                        rows.append({
                            "Item": item, "Result": "Not a URL",
                            "Risk Score": None, "Risk Level": ""
                        })
                    else:
                        data = get_website_result(normalize_url(item))
                        rows.append({
                            "Item": item,
                            "Result": data["result"],
                            "Risk Score": data["risk_score"],
                            "Risk Level": data["risk_level"]
                        })

                    progress.progress(index / len(items))

                progress.empty()

                st.session_state.bulk_web = pd.DataFrame(rows)
                st.session_state.bulk_web_truncated = truncated

                add_history_many([
                    {
                        "Type": "Website", "Item": r["Item"],
                        "Result": r["Result"],
                        "Risk Score": r["Risk Score"],
                        "Risk Level": r["Risk Level"]
                    }
                    for r in rows if r["Risk Score"] is not None
                ])

        frame = st.session_state.get("bulk_web")

        if frame is not None:

            if st.session_state.get("bulk_web_truncated"):
                st.info("Only the first 500 items were scanned.")

            show_bulk_summary(frame, ["phishing"])

            st.dataframe(frame, hide_index=True)

            st.download_button(
                "Download Results (CSV)",
                data=frame.to_csv(index=False).encode("utf-8"),
                file_name="bulk_website_results.csv",
                mime="text/csv",
                key="bulk_web_download"
            )

    # ---------------- SMS ----------------

    with tab_sms:

        sms_file = st.file_uploader(
            "CSV file with a column named message",
            type=["csv"],
            key="bulk_sms_file"
        )

        sms_text = st.text_area(
            "Or paste one message per line",
            height=150,
            key="bulk_sms_text",
            placeholder="You have won a free prize. Call now!\nSee you at class tomorrow."
        )

        if st.button(
            "Scan All Messages",
            key="bulk_sms_go",
            icon=":material/search:"
        ):
            items, truncated = collect_items(sms_file, sms_text, "message")

            if not items:
                st.warning("Please upload a CSV file or paste some messages.")

            elif sms_model is None:
                st.error("SMS model could not be loaded.")

            else:
                messages = [m for m in items if not looks_like_url(m)]

                labels = {}
                scores = {}

                if messages:
                    predicted = sms_model.predict(messages)
                    classes = list(sms_model.classes_)

                    try:
                        spam_chance = sms_model.predict_proba(messages)[
                            :, classes.index("spam")
                        ] * 100
                    except Exception:
                        spam_chance = [None] * len(messages)

                    for msg, label, chance in zip(messages, predicted, spam_chance):
                        labels[msg] = str(label)
                        scores[msg] = (
                            round(float(chance), 1) if chance is not None else None
                        )

                rows = []

                for item in items:
                    if item in labels:
                        score = scores[item]
                        rows.append({
                            "Item": item,
                            "Result": labels[item],
                            "Risk Score": score,
                            "Risk Level": level_of(score) if score is not None else ""
                        })
                    else:
                        rows.append({
                            "Item": item, "Result": "Not a message",
                            "Risk Score": None, "Risk Level": ""
                        })

                st.session_state.bulk_sms = pd.DataFrame(rows)
                st.session_state.bulk_sms_truncated = truncated

                add_history_many([
                    {
                        "Type": "SMS", "Item": r["Item"],
                        "Result": r["Result"],
                        "Risk Score": r["Risk Score"] if r["Risk Score"] is not None else "N/A",
                        "Risk Level": r["Risk Level"] or "N/A"
                    }
                    for r in rows if r["Result"] != "Not a message"
                ])

        frame = st.session_state.get("bulk_sms")

        if frame is not None:

            if st.session_state.get("bulk_sms_truncated"):
                st.info("Only the first 500 items were scanned.")

            show_bulk_summary(frame, ["spam"])

            st.dataframe(frame, hide_index=True)

            st.download_button(
                "Download Results (CSV)",
                data=frame.to_csv(index=False).encode("utf-8"),
                file_name="bulk_sms_results.csv",
                mime="text/csv",
                key="bulk_sms_download"
            )


# ==================================================
# 14B. INSIGHTS (DATA ANALYSIS + MODEL REPORT)
# ==================================================

elif page == "Insights":

    st.title("Insights")

    st.write(
        "Explore the datasets and see how well the AI models perform."
    )

    tab_data, tab_model = st.tabs(["Data Analysis", "Model Report"])

    # ---------------- DATA ANALYSIS ----------------

    with tab_data:

        sms_tab, web_tab = st.tabs(["SMS Dataset", "Website Dataset"])

        with sms_tab:

            sms_df = load_sms_data()

            if sms_df is None:
                st.info(
                    "data/clean.csv was not found. "
                    "Run python analysis.py to create it."
                )

            else:
                total = len(sms_df)
                spam_n = int((sms_df["label"] == "spam").sum())
                ham_n = total - spam_n

                c1, c2, c3 = st.columns(3)

                with c1:
                    mini_card("TOTAL MESSAGES", f"{total:,}")
                with c2:
                    mini_card(
                        "SPAM",
                        f"{spam_n:,} ({spam_n / total * 100:.1f}%)",
                        "#ff4d6d"
                    )
                with c3:
                    mini_card(
                        "NORMAL",
                        f"{ham_n:,} ({ham_n / total * 100:.1f}%)",
                        "#00e6a0"
                    )

                st.markdown("#### 1. How many spam and normal messages are there?")

                st.bar_chart(
                    pd.DataFrame(
                        {"Messages": [ham_n, spam_n]},
                        index=["Normal", "Spam"]
                    ),
                    color="#16c8ff"
                )

                st.markdown("#### 2. What percentage of messages is spam?")

                st.progress(spam_n / total)
                st.caption(
                    f"{spam_n / total * 100:.2f}% of the cleaned messages "
                    "are spam, so the dataset is imbalanced."
                )

                st.markdown("#### 3. Are spam messages longer on average?")

                avg = sms_df.groupby("label")["message_length"].mean()

                st.bar_chart(
                    pd.DataFrame(
                        {"Average length (characters)": [
                            avg.get("ham", 0), avg.get("spam", 0)
                        ]},
                        index=["Normal", "Spam"]
                    ),
                    color="#d9b66b"
                )
                st.caption(
                    f"Spam averages {avg.get('spam', 0):.1f} characters; "
                    f"normal messages average {avg.get('ham', 0):.1f}."
                )

                st.markdown("#### 4. Which words are common in spam messages?")

                words = (
                    sms_df.loc[sms_df["label"] == "spam", "message"]
                    .str.lower()
                    .str.findall(r"\b[a-z]{3,}\b")
                    .explode()
                    .value_counts()
                    .head(10)
                )

                st.bar_chart(
                    words.rename("Times used").to_frame(),
                    color="#ff4d6d"
                )

                st.markdown("#### 5. How does the spam rate change with length?")

                groups = pd.cut(
                    sms_df["message_length"],
                    bins=[0, 50, 100, 150, 200, 500, 100000],
                    labels=[
                        "1. 0-50", "2. 51-100", "3. 101-150",
                        "4. 151-200", "5. 201-500", "6. 501+"
                    ]
                )

                rate = (
                    (sms_df["label"] == "spam")
                    .groupby(groups, observed=False)
                    .mean() * 100
                )

                st.bar_chart(
                    rate.rename("Spam rate (%)").to_frame(),
                    color="#8a6bff"
                )

        with web_tab:

            web_df = load_website_data()

            if web_df is None:
                st.info(
                    "No website dataset found in data/processed. "
                    "Run python preprocess_dataset.py first."
                )

            else:
                total = len(web_df)
                phish_n = int((web_df["Website_Type"] == "Phishing").sum())
                legit_n = total - phish_n

                c1, c2, c3 = st.columns(3)

                with c1:
                    mini_card("TOTAL RECORDS", f"{total:,}")
                with c2:
                    mini_card(
                        "PHISHING",
                        f"{phish_n:,} ({phish_n / total * 100:.1f}%)",
                        "#ff4d6d"
                    )
                with c3:
                    mini_card(
                        "LEGITIMATE",
                        f"{legit_n:,} ({legit_n / total * 100:.1f}%)",
                        "#00e6a0"
                    )

                st.markdown("#### 1. Phishing and legitimate records")

                st.bar_chart(
                    pd.DataFrame(
                        {"Records": [legit_n, phish_n]},
                        index=["Legitimate", "Phishing"]
                    ),
                    color="#16c8ff"
                )

                st.markdown("#### 2. Class balance")

                st.progress(phish_n / total)
                st.caption(
                    f"{phish_n / total * 100:.2f}% phishing and "
                    f"{legit_n / total * 100:.2f}% legitimate, "
                    "so the dataset is well balanced."
                )

                st.markdown("#### 3. URL length feature by website type")

                st.bar_chart(
                    web_df.groupby("Website_Type")["URL_Length"]
                    .mean().rename("Average encoded value").to_frame(),
                    color="#d9b66b"
                )
                st.caption(
                    "Encoded values: 1 = short URL, 0 = medium, -1 = long. "
                    "A lower average means longer URLs."
                )

                st.markdown("#### 4. SSL state feature by website type")

                ssl_table = pd.crosstab(
                    web_df["Website_Type"], web_df["SSLfinal_State"]
                ).rename(columns={
                    -1: "No / untrusted SSL",
                    0: "Suspicious SSL",
                    1: "Trusted SSL"
                })

                st.bar_chart(ssl_table)

                st.markdown("#### 5. IP address feature by website type")

                ip_table = pd.crosstab(
                    web_df["Website_Type"], web_df["having_IP_Address"]
                ).rename(columns={
                    -1: "IP address used",
                    1: "Domain name used"
                })

                st.bar_chart(ip_table)

    # ---------------- MODEL REPORT ----------------

    with tab_model:

        st.info(
            "Website score = Random Forest model + rule-based red flags "
            "(IP address, @ symbol, shortener, fake brand names) + a list "
            "of trusted domains. Each model is chosen by comparing several "
            "algorithms with cross-validation."
        )

        reports = [
            ("Website Model", "metrics_website.json",
             "python train_model.py", "phishing"),
            ("SMS Model", "metrics_sms.json",
             "python train_sms_model.py", "spam"),
        ]

        for title, filename, command, positive in reports:

            st.markdown(f"### {title}")

            m = load_metrics(filename)

            if not m:
                st.info(f"No report yet. Run `{command}` to create it.")
                continue

            st.caption(f"{m['task']}  |  {m['model']}")

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                mini_card("ACCURACY", f"{m['accuracy'] * 100:.1f}%", "#16c8ff")
            with c2:
                mini_card("PRECISION", f"{m['precision'] * 100:.1f}%")
            with c3:
                mini_card("RECALL", f"{m['recall'] * 100:.1f}%")
            with c4:
                mini_card("F1 SCORE", f"{m['f1'] * 100:.1f}%")

            st.caption(
                f"Precision, recall and F1 are for the {positive} class. "
                f"Trained on {m['train_size']:,} samples and tested on "
                f"{m['test_size']:,} unseen samples."
            )

            if m.get("comparison"):

                st.markdown("**Model comparison**")

                table = pd.DataFrame(m["comparison"])

                for column in ["cv_score", "accuracy", "precision", "recall", "f1"]:
                    table[column] = (table[column] * 100).round(1)

                table.insert(
                    1, "Selected",
                    ["Yes" if n == m["model"] else "" for n in table["name"]]
                )

                table = table.rename(columns={
                    "name": "Model", "cv_score": "Cross-val. score (%)",
                    "accuracy": "Accuracy (%)", "precision": "Precision (%)",
                    "recall": "Recall (%)", "f1": "F1 (%)"
                })

                st.dataframe(table, hide_index=True)

                st.caption(
                    f"The best model is chosen by its {m.get('cv_metric', 'cross-validated score')} "
                    "on the training data, never by the test results."
                )

            labels = m["classes"]

            st.markdown("**Confusion matrix**")

            st.dataframe(
                pd.DataFrame(
                    m["confusion_matrix"],
                    index=[f"Actual: {c}" for c in labels],
                    columns=[f"Predicted: {c}" for c in labels]
                )
            )

            if "feature_importance" in m:

                st.markdown("**Most important URL features**")

                st.bar_chart(
                    pd.Series(m["feature_importance"])
                    .rename("Importance").to_frame(),
                    color="#d9b66b"
                )

            st.write("")

        st.warning(
            "These numbers come from a 20% test split of the project "
            "datasets. Real-world accuracy can be lower, especially for "
            "website checks, because the model only sees the URL text."
        )


# ==================================================
# 15. SCAN HISTORY
# ==================================================

elif page == "Scan History":

    st.title("Scan History")

    st.write(
        "Review your previous website and SMS scans."
    )

    history = st.session_state.scan_history

    if history:

        df = pd.DataFrame(history)

        filter_type = st.selectbox(
            "Filter Scan Type",
            ["All", "Website", "SMS"]
        )

        if filter_type != "All":

            df = df[df["Type"] == filter_type]

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Scan History CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="scamshield_scan_history.csv",
            mime="text/csv"
        )

        st.info(
            "Scan history is saved automatically and stays available "
            "after refreshing or restarting the app."
        )

        if st.button("Clear Scan History"):

            st.session_state.scan_history = []
            st.session_state.last_website_result = None
            st.session_state.last_sms_result = None

            save_history([])

            st.rerun()

    else:

        st.info("No scan history available yet.")


# ==================================================
# 16. FOOTER
# ==================================================

render_html("""
<div class="footer">
    <b>ScamShield AI</b><br>
    Intelligent Phishing & SMS Scam Detection<br><br>
    Built with Python, AI and Streamlit<br>
    © 2026 ScamShield AI | Educational Project
</div>
""")
