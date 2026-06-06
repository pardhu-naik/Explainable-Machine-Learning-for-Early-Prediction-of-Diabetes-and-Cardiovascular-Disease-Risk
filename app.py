# -*- coding: utf-8 -*-
"""
Explainable ML Web Application
================================
Interactive Streamlit dashboard for Diabetes & Cardiovascular Disease
risk prediction with SHAP and LIME explainability.

Launch:  streamlit run app.py
"""

import sys, io, os, base64, json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

# ── Project imports ──────────────────────────────────────────────
from config import MODEL_DIR, OUTPUT_DIR, DATA_DIR, DISEASE_CONFIGS, RANDOM_STATE
from explain import SHAPExplainer, LIMEExplainer

# ── Streamlit Page Configuration ────────────────────────────────
st.set_page_config(
    page_title="MediPredict AI — Disease Risk Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HELPER FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def img_to_base64(path: str) -> str:
    """Convert an image file to base64 string for CSS embedding."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def load_model_and_scaler(disease_type: str):
    """Load persisted model and scaler."""
    model_path = MODEL_DIR / f"{disease_type}_model.joblib"
    scaler_path = MODEL_DIR / f"{disease_type}_scaler.pkl"
    if not model_path.exists():
        return None, None
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    return model, scaler


def load_metrics(disease_type: str) -> dict:
    """Load saved metrics JSON."""
    p = OUTPUT_DIR / f"{disease_type}_metrics.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_training_data(disease_type: str):
    """Load preprocessed training data for explainers."""
    from preprocess import preprocess_pipeline
    data = preprocess_pipeline(disease_type, apply_smote=False)
    return data


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CUSTOM CSS — Premium Dark Theme
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def inject_css(disease_type: str):
    """Inject the complete custom CSS with dynamic disease theming."""

    # Load hero images
    static_dir = Path(__file__).parent / "static"
    diabetes_hero = static_dir / "diabetes_hero.png"
    cardio_hero = static_dir / "cardiovascular_hero.png"

    hero_img_path = diabetes_hero if disease_type == "diabetes" else cardio_hero

    if hero_img_path.exists():
        hero_b64 = img_to_base64(str(hero_img_path))
        hero_bg = f"url(data:image/png;base64,{hero_b64})"
    else:
        hero_bg = (
            "linear-gradient(135deg, #0a2463 0%, #1e6091 50%, #168aad 100%)"
            if disease_type == "diabetes"
            else "linear-gradient(135deg, #6b0f1a 0%, #b91c1c 50%, #dc2626 100%)"
        )

    # Accent colours per disease
    if disease_type == "diabetes":
        accent = "#00d4ff"
        accent_dark = "#0891b2"
        accent_glow = "rgba(0, 212, 255, 0.3)"
        gradient_start = "#0c1445"
        gradient_end = "#1a3a5c"
        card_border = "rgba(0, 212, 255, 0.15)"
    else:
        accent = "#ff4d6d"
        accent_dark = "#c81d4e"
        accent_glow = "rgba(255, 77, 109, 0.3)"
        gradient_start = "#1a0a0e"
        gradient_end = "#3d1520"
        card_border = "rgba(255, 77, 109, 0.15)"

    css = f"""
    <style>
    /* ─── Google Fonts ─── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Outfit:wght@300;400;500;600;700;800&display=swap');

    /* ─── Global Reset ─── */
    .stApp {{
        background: linear-gradient(165deg, {gradient_start} 0%, #0d1117 40%, {gradient_end} 100%);
        font-family: 'Inter', sans-serif;
    }}

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header {{visibility: hidden;}}
    .block-container {{
        padding-top: 0 !important;
        max-width: 1400px;
    }}

    /* ─── Hero Banner ─── */
    .hero-banner {{
        background: {hero_bg};
        background-size: cover;
        background-position: center;
        border-radius: 0 0 32px 32px;
        padding: 80px 60px 60px 60px;
        margin: -80px -60px 40px -60px;
        position: relative;
        overflow: hidden;
        min-height: 340px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .hero-banner::before {{
        content: '';
        position: absolute;
        inset: 0;
        background: linear-gradient(
            180deg,
            rgba(0,0,0,0.45) 0%,
            rgba(0,0,0,0.65) 60%,
            rgba(13,17,23,0.95) 100%
        );
        z-index: 1;
    }}
    .hero-content {{
        position: relative;
        z-index: 2;
    }}
    .hero-title {{
        font-family: 'Outfit', sans-serif;
        font-size: 3.2rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.15;
        margin-bottom: 12px;
        text-shadow: 0 2px 30px rgba(0,0,0,0.5);
    }}
    .hero-accent {{
        color: {accent};
        text-shadow: 0 0 40px {accent_glow};
    }}
    .hero-subtitle {{
        font-family: 'Inter', sans-serif;
        font-size: 1.15rem;
        font-weight: 300;
        color: rgba(255,255,255,0.75);
        max-width: 700px;
        line-height: 1.6;
    }}

    /* ─── Disease Selector Cards ─── */
    .disease-selector {{
        display: flex;
        gap: 20px;
        margin: 30px 0;
    }}
    .disease-card {{
        flex: 1;
        padding: 28px 24px;
        border-radius: 20px;
        cursor: pointer;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        border: 1px solid rgba(255,255,255,0.06);
        background: rgba(255,255,255,0.03);
        backdrop-filter: blur(20px);
        text-align: center;
    }}
    .disease-card:hover {{
        transform: translateY(-4px);
        box-shadow: 0 20px 60px rgba(0,0,0,0.3);
    }}
    .disease-card.active {{
        border-color: {accent};
        background: rgba(255,255,255,0.06);
        box-shadow: 0 0 40px {accent_glow}, inset 0 0 30px rgba(255,255,255,0.02);
    }}
    .disease-card .icon {{
        font-size: 3rem;
        margin-bottom: 12px;
    }}
    .disease-card .label {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        color: #fff;
    }}

    /* ─── Section Headers ─── */
    .section-header {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
        margin: 40px 0 8px 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }}
    .section-header .dot {{
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: {accent};
        box-shadow: 0 0 12px {accent_glow};
        display: inline-block;
    }}
    .section-sub {{
        font-size: 0.95rem;
        color: rgba(255,255,255,0.5);
        margin-bottom: 24px;
        font-weight: 300;
    }}

    /* ─── Glass Cards ─── */
    .glass-card {{
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border: 1px solid {card_border};
        border-radius: 20px;
        padding: 32px;
        margin-bottom: 24px;
        transition: all 0.3s ease;
    }}
    .glass-card:hover {{
        border-color: rgba(255,255,255,0.12);
        box-shadow: 0 8px 40px rgba(0,0,0,0.2);
    }}

    /* ─── Streamlit Widget Styling ─── */
    .stSlider > div > div {{
        background: rgba(255,255,255,0.08) !important;
    }}
    .stSlider [data-testid="stTickBar"] {{
        background: rgba(255,255,255,0.05) !important;
    }}

    div[data-testid="stSlider"] label {{
        color: rgba(255,255,255,0.85) !important;
        font-weight: 500 !important;
    }}
    div[data-testid="stNumberInput"] label {{
        color: rgba(255,255,255,0.85) !important;
        font-weight: 500 !important;
    }}
    .stSelectbox label, .stRadio label {{
        color: rgba(255,255,255,0.85) !important;
        font-weight: 500 !important;
    }}
    div[data-testid="stExpander"] {{
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
    }}

    /* ─── Predict Button ─── */
    .stButton > button {{
        background: linear-gradient(135deg, {accent_dark} 0%, {accent} 100%) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 16px 48px !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
        cursor: pointer !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 8px 30px {accent_glow} !important;
        width: 100% !important;
    }}
    .stButton > button:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 14px 45px {accent_glow} !important;
    }}
    .stButton > button:active {{
        transform: translateY(0) !important;
    }}

    /* ─── Result Gauge ─── */
    .result-container {{
        text-align: center;
        padding: 40px 30px;
    }}
    .risk-score {{
        font-family: 'Outfit', sans-serif;
        font-size: 5.5rem;
        font-weight: 900;
        background: linear-gradient(135deg, {accent}, #fff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
        margin-bottom: 8px;
    }}
    .risk-label {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.6rem;
        font-weight: 600;
        margin-top: 8px;
    }}
    .risk-low {{ color: #22c55e; text-shadow: 0 0 20px rgba(34,197,94,0.3); }}
    .risk-moderate {{ color: #f59e0b; text-shadow: 0 0 20px rgba(245,158,11,0.3); }}
    .risk-high {{ color: #ef4444; text-shadow: 0 0 20px rgba(239,68,68,0.3); }}

    .risk-bar-bg {{
        width: 100%;
        height: 12px;
        border-radius: 6px;
        background: rgba(255,255,255,0.08);
        margin: 20px 0 8px 0;
        overflow: hidden;
    }}
    .risk-bar-fill {{
        height: 100%;
        border-radius: 6px;
        transition: width 1.2s cubic-bezier(0.4, 0, 0.2, 1);
    }}

    /* ─── Metrics Cards ─── */
    .metric-row {{
        display: flex;
        gap: 16px;
        margin: 20px 0;
    }}
    .metric-box {{
        flex: 1;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 20px 16px;
        text-align: center;
    }}
    .metric-value {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.8rem;
        font-weight: 800;
        color: {accent};
    }}
    .metric-label {{
        font-size: 0.8rem;
        color: rgba(255,255,255,0.5);
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}

    /* ─── Feature Info Tooltip ─── */
    .feature-info {{
        font-size: 0.82rem;
        color: rgba(255,255,255,0.4);
        font-style: italic;
        margin-top: -8px;
        margin-bottom: 12px;
    }}

    /* ─── Footer ─── */
    .app-footer {{
        text-align: center;
        padding: 40px 0 20px 0;
        color: rgba(255,255,255,0.25);
        font-size: 0.85rem;
        border-top: 1px solid rgba(255,255,255,0.05);
        margin-top: 60px;
    }}

    /* ─── Tabs Styling ─── */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: rgba(255,255,255,0.03);
        border-radius: 14px;
        padding: 6px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px;
        padding: 10px 24px;
        color: rgba(255,255,255,0.6) !important;
        font-weight: 500;
    }}
    .stTabs [aria-selected="true"] {{
        background: rgba(255,255,255,0.08) !important;
        color: #fff !important;
    }}

    /* ─── Animations ─── */
    @keyframes fadeInUp {{
        from {{ opacity: 0; transform: translateY(30px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes pulse {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.6; }}
    }}
    .animate-in {{
        animation: fadeInUp 0.6s ease-out forwards;
    }}
    .pulse {{ animation: pulse 2s ease-in-out infinite; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  UI COMPONENTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def render_hero(disease_type: str):
    """Render the dynamic hero banner."""
    if disease_type == "diabetes":
        title = 'Diabetes <span class="hero-accent">Risk Assessment</span>'
        subtitle = (
            "Powered by explainable machine learning. Enter your clinical "
            "parameters below to receive a personalised diabetes risk score "
            "with transparent AI reasoning."
        )
    else:
        title = 'Cardiovascular <span class="hero-accent">Risk Assessment</span>'
        subtitle = (
            "AI-driven heart disease prediction with full clinical transparency. "
            "Input your health metrics to understand your cardiovascular risk "
            "with SHAP and LIME explanations."
        )

    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-content animate-in">
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_disease_selector():
    """Render disease selection cards and return chosen disease."""
    col1, col2 = st.columns(2)
    with col1:
        diabetes_clicked = st.button(
            "🩸  Diabetes Risk Assessment",
            key="btn_diabetes",
            use_container_width=True,
        )
    with col2:
        cardio_clicked = st.button(
            "❤️  Cardiovascular Risk Assessment",
            key="btn_cardio",
            use_container_width=True,
        )

    if diabetes_clicked:
        st.session_state["disease"] = "diabetes"
    elif cardio_clicked:
        st.session_state["disease"] = "cardiovascular"

    if "disease" not in st.session_state:
        st.session_state["disease"] = "diabetes"

    return st.session_state["disease"]


def render_input_form(disease_type: str) -> dict:
    """Render the patient feature input form."""
    cfg = DISEASE_CONFIGS[disease_type]
    feature_cols = cfg["raw_feature_columns"]
    feat_desc = cfg.get("feature_descriptions", {})
    feat_ranges = cfg.get("feature_ranges", {})
    values = {}

    if disease_type == "diabetes":
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("##### 🔬 Metabolic Indicators")
            values["Glucose"] = st.slider(
                "Plasma Glucose (mg/dL)",
                min_value=0, max_value=200, value=120,
                help=feat_desc.get("Glucose", ""),
            )
            values["Insulin"] = st.slider(
                "Serum Insulin (uU/mL)",
                min_value=0, max_value=850, value=80,
                help=feat_desc.get("Insulin", ""),
            )
            values["BMI"] = st.slider(
                "Body Mass Index (kg/m\u00b2)",
                min_value=0.0, max_value=70.0, value=32.0, step=0.1,
                help=feat_desc.get("BMI", ""),
            )
            values["DiabetesPedigreeFunction"] = st.slider(
                "Diabetes Pedigree Function",
                min_value=0.05, max_value=2.50, value=0.47, step=0.01,
                help=feat_desc.get("DiabetesPedigreeFunction", ""),
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("##### 🩺 Clinical Measurements")
            values["Pregnancies"] = st.slider(
                "Number of Pregnancies",
                min_value=0, max_value=17, value=3,
                help=feat_desc.get("Pregnancies", ""),
            )
            values["BloodPressure"] = st.slider(
                "Diastolic Blood Pressure (mm Hg)",
                min_value=0, max_value=130, value=72,
                help=feat_desc.get("BloodPressure", ""),
            )
            values["SkinThickness"] = st.slider(
                "Skin Thickness (mm)",
                min_value=0, max_value=100, value=29,
                help=feat_desc.get("SkinThickness", ""),
            )
            values["Age"] = st.slider(
                "Age (years)",
                min_value=21, max_value=81, value=33,
                help=feat_desc.get("Age", ""),
            )
            st.markdown('</div>', unsafe_allow_html=True)

    else:  # cardiovascular
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("##### 🫀 Cardiovascular Indicators")
            values["ap_hi"] = st.slider(
                "Systolic Blood Pressure (mmHg)",
                min_value=60, max_value=250, value=120,
                help=feat_desc.get("ap_hi", ""),
            )
            values["ap_lo"] = st.slider(
                "Diastolic Blood Pressure (mmHg)",
                min_value=40, max_value=150, value=80,
                help=feat_desc.get("ap_lo", ""),
            )
            values["cholesterol"] = st.select_slider(
                "Cholesterol Level",
                options=[1, 2, 3],
                value=1,
                format_func=lambda x: {
                    1: "1 — Normal", 2: "2 — Above Normal",
                    3: "3 — Well Above Normal"
                }[x],
                help=feat_desc.get("cholesterol", ""),
            )
            values["gluc"] = st.select_slider(
                "Glucose Level",
                options=[1, 2, 3],
                value=1,
                format_func=lambda x: {
                    1: "1 — Normal", 2: "2 — Above Normal",
                    3: "3 — Well Above Normal"
                }[x],
                help=feat_desc.get("gluc", ""),
            )
            values["weight"] = st.slider(
                "Weight (kg)",
                min_value=30.0, max_value=200.0, value=70.0, step=0.5,
                help=feat_desc.get("weight", ""),
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("##### 📋 Demographics & Lifestyle")
            values["age"] = st.slider(
                "Age (days)",
                min_value=10000, max_value=25000, value=18000,
                help=feat_desc.get("age", ""),
            )
            st.markdown(
                f'<div class="feature-info">~{values["age"] // 365} years old</div>',
                unsafe_allow_html=True,
            )
            values["gender"] = st.radio(
                "Gender",
                options=[1, 2],
                format_func=lambda x: "Women" if x == 1 else "Men",
                horizontal=True,
                help=feat_desc.get("gender", ""),
            )
            values["height"] = st.slider(
                "Height (cm)",
                min_value=100, max_value=250, value=165,
                help=feat_desc.get("height", ""),
            )
            values["smoke"] = st.radio(
                "Smoking", options=[0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
                horizontal=True,
            )
            values["alco"] = st.radio(
                "Alcohol Intake", options=[0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
                horizontal=True,
            )
            values["active"] = st.radio(
                "Physical Activity", options=[0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
                horizontal=True,
                index=1,
            )
            st.markdown('</div>', unsafe_allow_html=True)

    # Reorder values to match feature_columns order
    ordered = [values[c] for c in feature_cols]
    return dict(zip(feature_cols, ordered))


def render_prediction_result(prob: float, disease_type: str):
    """Render the prediction result with animated gauge."""
    cfg = DISEASE_CONFIGS[disease_type]
    pct = prob * 100

    if pct < 35:
        risk_class = "risk-low"
        risk_text = "Low Risk"
        bar_color = "linear-gradient(90deg, #22c55e, #4ade80)"
    elif pct < 65:
        risk_class = "risk-moderate"
        risk_text = "Moderate Risk"
        bar_color = "linear-gradient(90deg, #f59e0b, #fbbf24)"
    else:
        risk_class = "risk-high"
        risk_text = "High Risk"
        bar_color = "linear-gradient(90deg, #ef4444, #f87171)"

    st.markdown(f"""
    <div class="glass-card result-container animate-in">
        <div style="font-size:0.9rem; color:rgba(255,255,255,0.5); text-transform:uppercase;
                    letter-spacing:2px; margin-bottom:8px;">
            {cfg['positive_label']} Risk Score
        </div>
        <div class="risk-score">{pct:.1f}%</div>
        <div class="risk-label {risk_class}">{risk_text}</div>
        <div class="risk-bar-bg">
            <div class="risk-bar-fill" style="width:{pct}%; background:{bar_color};"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.75rem;
                    color:rgba(255,255,255,0.3); margin-top:4px;">
            <span>0%</span>
            <span>50%</span>
            <span>100%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_model_metrics(disease_type: str):
    """Display saved model performance metrics."""
    metrics = load_metrics(disease_type)
    if not metrics:
        return

    st.markdown("""
    <div class="section-header">
        <span class="dot"></span> Model Performance
    </div>
    <div class="section-sub">Hold-out test set evaluation metrics for all trained models</div>
    """, unsafe_allow_html=True)

    for name, m in metrics.items():
        cols = st.columns(5)
        cols[0].metric(f"{name}", "")
        cols[1].metric("Accuracy", f"{m['accuracy']:.2%}")
        cols[2].metric("AUC-ROC", f"{m['auc_roc']:.4f}")
        cols[3].metric("F1 Score", f"{m['f1']:.4f}")
        cols[4].metric("Recall", f"{m['recall']:.2%}")


def render_shap_explanation(model, X_train, feature_names, X_instance, disease_type):
    """Generate and display SHAP plots."""
    try:
        shap_exp = SHAPExplainer(model, X_train, feature_names, disease_type)

        tab1, tab2, tab3 = st.tabs([
            "🎯 Your Feature Impact",
            "🌍 Global Importance",
            "📊 Mean SHAP Bar Chart",
        ])

        with tab1:
            fig = shap_exp.plot_force_local(
                X_instance, save=False, patient_id=0,
            )
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "**How to read:** Red bars push risk UP, blue bars pull it DOWN. "
                "Longer bars = stronger effect on the prediction."
            )

        with tab2:
            # Use a sample of training data for global plot
            sample_size = min(200, len(X_train))
            fig = shap_exp.plot_global_importance(
                X_train[:sample_size], save=False,
            )
            st.pyplot(fig)
            plt.close(fig)

        with tab3:
            sample_size = min(200, len(X_train))
            fig = shap_exp.plot_bar_importance(
                X_train[:sample_size], save=False,
            )
            st.pyplot(fig)
            plt.close(fig)

    except Exception as e:
        st.warning(f"SHAP explanation could not be generated: {e}")


def render_lime_explanation(model, X_train, feature_names, X_instance, disease_type):
    """Generate and display LIME plot."""
    try:
        lime_exp = LIMEExplainer(
            model, X_train, feature_names, disease_type=disease_type,
        )
        fig = lime_exp.plot_lime_explanation(
            X_instance, save=False, patient_id=0,
        )
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "**LIME** fits a simple model around your specific prediction to show "
            "which features contributed most. Red = increases risk, Blue = decreases risk."
        )
    except Exception as e:
        st.warning(f"LIME explanation could not be generated: {e}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN APPLICATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    # ── Disease Selector (renders at top, before CSS) ──
    disease_type = render_disease_selector()

    # ── Inject Dynamic CSS ──
    inject_css(disease_type)

    # ── Hero Banner ──
    render_hero(disease_type)

    # ── Check Model Exists ──
    model, scaler = load_model_and_scaler(disease_type)
    if model is None:
        st.error(
            f"No trained model found for **{disease_type}**. "
            f"Please run `python run_pipeline.py --disease {disease_type}` first."
        )
        return

    # ── Section: Patient Input ──
    st.markdown("""
    <div class="section-header">
        <span class="dot"></span> Patient Clinical Parameters
    </div>
    <div class="section-sub">Adjust the sliders to match the patient's health profile</div>
    """, unsafe_allow_html=True)

    feature_values = render_input_form(disease_type)
    cfg = DISEASE_CONFIGS[disease_type]
    
    # Run clinical feature engineering on user input
    from preprocess import engineer_features
    raw_df = pd.DataFrame([feature_values])
    engineered_df = engineer_features(raw_df, disease_type)
    
    feature_names = cfg["feature_columns"]
    X_input = engineered_df[feature_names].values

    # Scale input
    if scaler is not None:
        X_scaled = scaler.transform(X_input)
    else:
        X_scaled = X_input

    # ── Predict Button ──
    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button(
        "🔍  Analyse Risk",
        key="predict_btn",
        use_container_width=True,
    )

    if predict_clicked:
        st.session_state["show_results"] = True
        st.session_state["X_scaled"] = X_scaled

    if st.session_state.get("show_results"):
        X_scaled = st.session_state.get("X_scaled", X_scaled)

        # ── Prediction ──
        prob = model.predict_proba(X_scaled)[0][1]
        st.markdown("<br>", unsafe_allow_html=True)

        # ── Results Section ──
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            render_prediction_result(prob, disease_type)

        with res_col2:
            prediction_label = cfg["positive_label"] if prob >= 0.5 else cfg["negative_label"]
            st.markdown(f"""
            <div class="glass-card animate-in" style="padding:30px;">
                <div style="font-size:0.85rem; color:rgba(255,255,255,0.5); text-transform:uppercase;
                            letter-spacing:2px; margin-bottom:16px;">Prediction Summary</div>
                <div style="font-size:1.3rem; color:#fff; font-weight:600; margin-bottom:20px;">
                    The model predicts: <span style="color:{'#ef4444' if prob >= 0.5 else '#22c55e'};">
                    {prediction_label}</span>
                </div>
                <div class="metric-row">
                    <div class="metric-box">
                        <div class="metric-value">{prob:.1%}</div>
                        <div class="metric-label">Positive Prob</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-value">{1 - prob:.1%}</div>
                        <div class="metric-label">Negative Prob</div>
                    </div>
                </div>
                <div style="font-size:0.8rem; color:rgba(255,255,255,0.35); margin-top:16px;">
                    This is an AI-assisted screening tool. Always consult a qualified
                    healthcare professional for clinical decisions.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Explainability Section ──
        st.markdown("""
        <div class="section-header">
            <span class="dot"></span> AI Explainability
        </div>
        <div class="section-sub">
            Understand WHY the model made this prediction — powered by SHAP and LIME
        </div>
        """, unsafe_allow_html=True)

        # Load training data for explainers
        with st.spinner("Computing explanations..."):
            data = load_training_data(disease_type)
            X_train = data["X_train"]

            # SHAP
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("#### 🧠 SHAP Explanations")
            render_shap_explanation(
                model, X_train, feature_names,
                X_scaled[0], disease_type,
            )
            st.markdown('</div>', unsafe_allow_html=True)

            # LIME
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("#### 🍋 LIME Explanation")
            render_lime_explanation(
                model, X_train, feature_names,
                X_scaled[0], disease_type,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Model Metrics ──
        with st.expander("📈 View Model Performance Metrics", expanded=False):
            render_model_metrics(disease_type)

    # ── Footer ──
    st.markdown("""
    <div class="app-footer">
        <div style="font-family:'Outfit',sans-serif; font-size:1rem; font-weight:600;
                    color:rgba(255,255,255,0.4); margin-bottom:6px;">
            MediPredict AI
        </div>
        <div>
            Explainable Machine Learning for Early Prediction of Diabetes
            & Cardiovascular Disease Risk
        </div>
        <div style="margin-top:4px;">
            Built with Streamlit, SHAP, LIME, XGBoost, and scikit-learn
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
