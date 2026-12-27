"""Streamlit interface for the selected malicious-URL classifier."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from malicious_url_detector.features.url_features import (  # noqa: E402
    FEATURE_COLUMNS,
    extract_url_features,
)
from malicious_url_detector.models.predictor import (  # noqa: E402
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_MODEL_PATH,
    URLPredictionError,
    load_url_predictor,
)


st.set_page_config(
    page_title="Malicious URL Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# Custom styling is presentation-only. It does not change model inference.
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --bg: #08111f;
        --panel: #101d2d;
        --panel-soft: #132438;
        --border: #263c52;
        --text: #e8f2fb;
        --muted: #91a8bd;
        --teal: #20d9c2;
        --cyan: #64c8ff;
        --red: #ff6477;
    }

    html, body, [class*="css"] {
        font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif;
    }

    .stApp {
        color: var(--text);
        background:
            radial-gradient(ellipse at 15% 0%, rgba(32, 217, 194, 0.12), transparent 34%),
            radial-gradient(ellipse at 92% 12%, rgba(52, 139, 210, 0.13), transparent 30%),
            linear-gradient(145deg, #08111f 0%, #0a1626 52%, #0b1422 100%);
    }

    /* Hide Streamlit's native top header so it cannot overlap the custom navbar. */
    header[data-testid="stHeader"] {
        display: none !important;
        height: 0 !important;
    }

    [data-testid="stToolbar"] {
        display: none !important;
    }

    /* Keep the custom navbar inside the page flow with clear space above it. */
    [data-testid="stAppViewContainer"] > .main {
        padding-top: 0 !important;
    }

    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3, p, label, span, div {
        letter-spacing: normal;
    }

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.25rem 0 1.4rem 0;
        border-bottom: 1px solid rgba(100, 200, 255, 0.16);
        margin-bottom: 2.1rem;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        color: #e8f2fb;
        font-size: 0.9rem;
        font-weight: 750;
        letter-spacing: 0.09em;
    }

    .brand-icon {
        display: grid;
        place-items: center;
        width: 2.45rem;
        height: 2.45rem;
        border: 1px solid rgba(32, 217, 194, 0.48);
        border-radius: 0.8rem;
        color: var(--teal);
        background: rgba(32, 217, 194, 0.09);
        font-size: 1.2rem;
    }

    .topbar-status {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.42rem 0.72rem;
        border: 1px solid rgba(32, 217, 194, 0.25);
        border-radius: 999px;
        background: rgba(32, 217, 194, 0.07);
        color: #8cebdd;
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.1em;
    }

    .status-dot {
        width: 0.45rem;
        height: 0.45rem;
        border-radius: 50%;
        background: var(--teal);
        box-shadow: 0 0 10px rgba(32, 217, 194, 0.7);
    }

    .hero {
        padding: 0.3rem 0 1.8rem 0;
    }

    .eyebrow, .section-kicker {
        color: var(--teal);
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }

    .hero-title {
        margin: 0.65rem 0 0.75rem 0;
        color: #f0f7ff;
        font-size: clamp(2.15rem, 5vw, 3.4rem);
        font-weight: 780;
        line-height: 1.08;
        letter-spacing: -0.045em;
    }

    .hero-title .accent {
        color: var(--teal);
    }

    .hero-copy {
        max-width: 700px;
        margin: 0;
        color: var(--muted);
        font-size: 1.02rem;
        line-height: 1.75;
    }

    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 1.25rem;
    }

    .hero-tag {
        padding: 0.38rem 0.65rem;
        border: 1px solid rgba(100, 200, 255, 0.18);
        border-radius: 0.45rem;
        background: rgba(16, 29, 45, 0.72);
        color: #a9c5da;
        font-size: 0.7rem;
        font-weight: 650;
        letter-spacing: 0.06em;
    }

    .section-kicker {
        margin: 1.15rem 0 0.75rem 0;
        color: #77cfe9;
    }

    div[data-testid="stForm"] {
        padding: 1.35rem 1.4rem 1.15rem 1.4rem;
        border: 1px solid var(--border);
        border-radius: 1rem;
        background: linear-gradient(145deg, rgba(17, 32, 49, 0.96), rgba(13, 26, 42, 0.96));
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.18);
    }

    div[data-testid="stTextInput"] label {
        color: #d6e6f3;
        font-weight: 650;
    }

    div[data-testid="stTextInput"] input {
        min-height: 3.15rem;
        border: 1px solid #304a63;
        border-radius: 0.7rem;
        background: #091626;
        color: #e8f2fb;
        caret-color: var(--teal);
    }

    div[data-testid="stTextInput"] input:focus {
        border-color: var(--teal);
        box-shadow: 0 0 0 1px rgba(32, 217, 194, 0.35);
    }

    div[data-testid="stTextInput"] input::placeholder {
        color: #718ba2;
    }

    .stButton > button, div[data-testid="stFormSubmitButton"] button {
        min-height: 2.9rem;
        border: 1px solid rgba(32, 217, 194, 0.65);
        border-radius: 0.7rem;
        background: linear-gradient(105deg, #087f79, #119b91);
        color: #f2fffd;
        font-weight: 800;
        letter-spacing: 0.055em;
        box-shadow: 0 8px 22px rgba(8, 127, 121, 0.2);
        transition: transform 120ms ease, filter 120ms ease;
    }

    .stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover {
        border-color: #6ef0dc;
        background: linear-gradient(105deg, #09988f, #16aa9d);
        color: white;
        filter: brightness(1.08);
        transform: translateY(-1px);
    }

    div[data-testid="stAlert"] {
        border-radius: 0.75rem;
    }

    .result-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.9rem;
        padding: 1.05rem 1.2rem;
        border: 1px solid;
        border-radius: 0.85rem;
        margin: 0.7rem 0 0.85rem 0;
    }

    .result-banner.malicious {
        border-color: rgba(255, 100, 119, 0.42);
        background: linear-gradient(100deg, rgba(112, 31, 51, 0.38), rgba(37, 24, 40, 0.5));
    }

    .result-banner.benign {
        border-color: rgba(32, 217, 194, 0.35);
        background: linear-gradient(100deg, rgba(13, 91, 84, 0.32), rgba(17, 43, 53, 0.5));
    }

    .result-label {
        font-size: 1rem;
        font-weight: 850;
        letter-spacing: 0.07em;
    }

    .malicious .result-label { color: #ff8795; }
    .benign .result-label { color: #65e4d1; }

    .result-explainer {
        color: #a9bdcf;
        font-size: 0.82rem;
    }

    .result-chip {
        padding: 0.35rem 0.65rem;
        border: 1px solid rgba(145, 168, 189, 0.24);
        border-radius: 999px;
        color: #b7c9d9;
        font-size: 0.68rem;
        font-weight: 750;
        letter-spacing: 0.08em;
    }

    /* Custom metric cards keep labels readable across Streamlit versions. */
    .metric-display {
        min-height: 7.1rem;
        padding: 0.9rem 1rem;
        border: 1px solid var(--border);
        border-radius: 0.8rem;
        background: rgba(16, 29, 45, 0.88);
        box-sizing: border-box;
    }

    .metric-display-label {
        color: #cbd5df !important;
        opacity: 1 !important;
        font-size: 0.875rem;
        line-height: 1.35;
        font-weight: 400;
        margin-bottom: 0.45rem;
    }

    .metric-display-value {
        color: #e8f2fb !important;
        font-size: 2.25rem;
        line-height: 1.2;
        font-weight: 400;
        letter-spacing: -0.035em;
    }

    div[data-testid="stProgress"] > div {
        background: #1b3045;
        border-radius: 999px;
    }

    div[data-testid="stProgress"] > div > div {
        background: linear-gradient(90deg, #087f79, #20d9c2, #64c8ff);
        border-radius: 999px;
    }

    /* One continuous outer border; remove Streamlit's nested border layers. */
    div[data-testid="stExpander"] {
        border: 1px solid var(--border) !important;
        border-radius: 0.8rem !important;
        background: rgba(16, 29, 45, 0.72) !important;
        padding: 0 !important;
        overflow: hidden !important;
        box-shadow: none !important;
    }

    div[data-testid="stExpander"] > details {
        border: 0 !important;
        border-radius: inherit !important;
        margin: 0 !important;
        overflow: hidden !important;
        box-shadow: none !important;
        outline: 0 !important;
    }

    /* Keep the title readable and align its corners with the outer frame. */
    div[data-testid="stExpander"] > details > summary {
        background: rgba(16, 29, 45, 0.96) !important;
        color: #e8f2fb !important;
        border: 0 !important;
        border-radius: 0.75rem !important;
        outline: 0 !important;
        box-shadow: none !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition:
            background 180ms ease,
            color 180ms ease,
            box-shadow 180ms ease !important;
    }

    div[data-testid="stExpander"] > details[open] > summary {
        background: linear-gradient(
            100deg,
            rgba(32, 217, 194, 0.12),
            rgba(100, 200, 255, 0.08)
        ) !important;
        color: #e8f2fb !important;
        border-radius: 0.75rem 0.75rem 0 0 !important;
        border-bottom: 1px solid rgba(100, 200, 255, 0.18) !important;
    }

    /* Subtle hover feedback makes the clickable expander affordance clear. */
    div[data-testid="stExpander"] > details:not([open]) > summary:hover {
        background: linear-gradient(
            100deg,
            rgba(32, 217, 194, 0.16),
            rgba(100, 200, 255, 0.10)
        ) !important;
        color: #f3fcff !important;
        box-shadow: inset 3px 0 0 rgba(32, 217, 194, 0.9) !important;
    }

    div[data-testid="stExpander"] > details[open] > summary:hover {
        background: linear-gradient(
            100deg,
            rgba(32, 217, 194, 0.20),
            rgba(100, 200, 255, 0.13)
        ) !important;
        color: #ffffff !important;
    }

    div[data-testid="stExpander"] > details > summary:focus-visible {
        outline: 2px solid rgba(100, 200, 255, 0.75) !important;
        outline-offset: -3px !important;
    }

    div[data-testid="stExpander"] > details > summary,
    div[data-testid="stExpander"] > details > summary * {
        color: #e8f2fb !important;
    }

    div[data-testid="stExpander"] > details > summary svg {
        fill: #20d9c2 !important;
        color: #20d9c2 !important;
    }

    /* Keep the expanded content inside the same rounded outer frame. */
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        border: 0 !important;
        border-radius: 0 0 0.75rem 0.75rem !important;
        background: transparent !important;
        box-shadow: none !important;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 0.65rem;
        overflow: hidden;
    }

    hr {
        border-color: rgba(100, 200, 255, 0.16);
        margin-top: 2rem;
        margin-bottom: 1.35rem;
    }

    .footer-note {
        padding: 1rem 1.1rem;
        border: 1px solid rgba(255, 190, 100, 0.2);
        border-radius: 0.8rem;
        background: rgba(91, 65, 31, 0.13);
        color: #b7c0c9;
        font-size: 0.82rem;
        line-height: 1.7;
    }

    .footer-meta {
        margin-top: 1rem;
        color: #70869b;
        font-size: 0.68rem;
        letter-spacing: 0.09em;
        text-align: center;
    }

    @media (max-width: 700px) {
        .block-container {
            padding: 1.2rem 1rem 2rem;
        }
        .topbar {
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 2.15rem;
        }
        div[data-testid="stForm"] {
            padding: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model Random Forest...")
def get_predictor(model_path: str):
    """Cache the loaded estimator for the lifetime of the Streamlit process."""
    return load_url_predictor(
        model_path=model_path,
        decision_threshold=DEFAULT_DECISION_THRESHOLD,
    )


# Header and introduction
st.markdown(
    """
    <div class="topbar">
        <div class="brand-lockup">
            <div class="brand-icon">⌘</div>
            <div>URL THREAT INTELLIGENCE</div>
        </div>
        <div class="topbar-status"><span class="status-dot"></span> LOCAL INFERENCE</div>
    </div>
    <section class="hero">
        <div class="eyebrow">THREAT ANALYSIS / MACHINE LEARNING</div>
        <h1 class="hero-title">Malicious URL <span class="accent">Detection</span></h1>
        <p class="hero-copy">
            Analisis karakteristik struktural URL menggunakan model Random Forest.
            Pemeriksaan dilakukan secara lokal; aplikasi tidak membuka atau mengunjungi URL.
        </p>
        <div class="hero-tags">
            <span class="hero-tag">17 STRUCTURAL FEATURES</span>
            <span class="hero-tag">RANDOM FOREST</span>
            <span class="hero-tag">LOCAL PROCESSING</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-kicker">01 / URL SCAN</div>', unsafe_allow_html=True)

with st.form("url_prediction_form"):
    submitted_url = st.text_input(
        "URL yang ingin dianalisis",
        placeholder="https://example.com/path?query=value",
        help="Masukkan URL sebagai teks. Aplikasi hanya mengekstrak fitur struktural.",
    )
    submitted = st.form_submit_button("⌁  ANALYZE URL", type="primary", use_container_width=True)

if submitted:
    try:
        predictor = get_predictor(str(DEFAULT_MODEL_PATH))
        prediction = predictor.predict(submitted_url)
        st.session_state["last_prediction"] = {
            "url": prediction.url,
            "label": prediction.label,
            "malicious_probability": prediction.malicious_probability,
            "decision_threshold": prediction.decision_threshold,
        }
    except URLPredictionError as exc:
        st.error(str(exc))
        st.session_state.pop("last_prediction", None)

result = st.session_state.get("last_prediction")
if result:
    st.markdown('<div class="section-kicker">02 / ANALYSIS RESULT</div>', unsafe_allow_html=True)

    probability = float(result["malicious_probability"])
    threshold = float(result["decision_threshold"])
    is_malicious = result["label"] == "Malicious"

    if is_malicious:
        status_class = "malicious"
        status_text = "MALICIOUS CLASSIFICATION"
        status_note = "Model mengklasifikasikan URL ini sebagai malicious."
    else:
        status_class = "benign"
        status_text = "BENIGN CLASSIFICATION"
        status_note = "Model mengklasifikasikan URL ini sebagai benign; ini bukan jaminan keamanan."

    st.markdown(
        f"""
        <div class="result-banner {status_class}">
            <div>
                <div class="result-label">{status_text}</div>
                <div class="result-explainer">{status_note}</div>
            </div>
            <div class="result-chip">THRESHOLD: {threshold:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.code(result["url"], language=None)

    metric_col, threshold_col = st.columns(2)
    metric_col.markdown(
        f"""
        <div class="metric-display">
            <div class="metric-display-label">Malicious probability</div>
            <div class="metric-display-value">{probability:.2%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    threshold_col.markdown(
        f"""
        <div class="metric-display">
            <div class="metric-display-label">Decision threshold</div>
            <div class="metric-display-value">{threshold:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(probability, text="Model score for malicious class")
    st.caption(
        f"Aturan keputusan: skor ≥ {threshold:.2f} diklasifikasikan sebagai Malicious; "
        f"skor di bawah threshold diklasifikasikan sebagai Benign."
    )

    with st.expander("Lihat 17 fitur struktural yang dianalisis"):
        feature_record = extract_url_features(result["url"])
        feature_table = pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Value": [feature_record[column] for column in FEATURE_COLUMNS],
            }
        )
        st.dataframe(feature_table, hide_index=True, use_container_width=True)

st.divider()
st.markdown(
    """
    <div class="footer-note">
        <strong>Catatan keamanan:</strong> hasil BENIGN bukan jaminan bahwa URL aman.
        Model menggunakan 17 fitur struktural dan tidak memeriksa reputasi domain, DNS,
        isi halaman, sertifikat, atau perilaku situs. Hasil ini merupakan alat bantu
        analisis dan tidak boleh menjadi satu-satunya dasar keputusan keamanan.
    </div>
    <div class="footer-meta">
        MALICIOUS URL DETECTION &nbsp;•&nbsp; RANDOM FOREST MODEL &nbsp;•&nbsp; LOCAL URL FEATURE ANALYSIS
    </div>
    """,
    unsafe_allow_html=True,
)
