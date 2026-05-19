"""
Clinical Decision Support Dashboard
====================================
Streamlit-based web application for clinicians to:
  1. Input patient physiological / lifestyle data
  2. View real-time risk predictions with Plotly Gauge Charts
  3. Inspect SHAP and LIME explanations instantly (What-If Analysis)
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import json
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime

from config import MODEL_DIR, OUTPUT_DIR, DISEASE_CONFIGS, DATA_DIR
from preprocess import preprocess_pipeline
from explain import SHAPExplainer, LIMEExplainer

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG & CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical Risk Prediction — XAI Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.18);
}
.main-header h1 {
    margin: 0; font-size: 1.9rem; font-weight: 700;
    letter-spacing: -0.5px;
}
.main-header p {
    margin: 0.4rem 0 0 0; opacity: 0.85; font-size: 1rem;
}

.section-title {
    font-size: 1.25rem; font-weight: 600; color: #2c5364;
    margin: 1.5rem 0 0.8rem 0;
    border-bottom: 2px solid #e9ecef; padding-bottom: 0.4rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  HELPER: load model & data (cached)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_data(disease_type: str):
    """Load trained model, scaler, and training data."""
    model_path = MODEL_DIR / f"{disease_type}_model.joblib"
    scaler_path = MODEL_DIR / f"{disease_type}_scaler.pkl"

    if not model_path.exists():
        return None, None, None, None

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None

    # Load training data for explainers
    data = preprocess_pipeline(disease_type, apply_smote=False)
    return model, scaler, data["X_train"], data["feature_names"]


@st.cache_data
def load_metrics(disease_type: str):
    """Load saved evaluation metrics."""
    p = OUTPUT_DIR / f"{disease_type}_metrics.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


# ─────────────────────────────────────────────────────────────
#  UI COMPONENTS
# ─────────────────────────────────────────────────────────────
def render_header():
    st.markdown(
        """<div class="main-header">
            <h1>🏥 Explainable ML — Clinical Risk Prediction</h1>
            <p>AI-powered early detection of Diabetes &amp;
               Cardiovascular Disease with interactive real-time What-If analysis</p>
        </div>""",
        unsafe_allow_html=True,
    )


def render_plotly_gauge(prob: float, label: str):
    """Render a dynamic Plotly gauge chart for the probability."""
    pct = prob * 100
    
    # Determine color based on risk level
    if pct < 30:
        bar_color = "#00b09b"  # Green
    elif pct < 70:
        bar_color = "#f7971e"  # Yellow
    else:
        bar_color = "#e53935"  # Red
        
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        title={'text': f"<b>{label} Probability</b><br><span style='font-size:0.8em;color:gray'>Real-time risk assessment</span>", 'font': {'size': 24}},
        number={'suffix': "%", 'font': {'size': 50, 'color': bar_color, 'weight': 'bold'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': bar_color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': "rgba(0, 176, 155, 0.2)"},
                {'range': [30, 70], 'color': "rgba(247, 151, 30, 0.2)"},
                {'range': [70, 100], 'color': "rgba(229, 57, 53, 0.2)"}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': pct
            }
        }
    ))
    
    fig.update_layout(
        height=350, 
        margin=dict(l=20, r=20, t=50, b=20),
        font={'family': "Inter, sans-serif"}
    )
    
    st.plotly_chart(fig, use_container_width=True)


def create_patient_report(patient: dict, prob: float, disease: str) -> str:
    """Generate a clean text report for the patient."""
    label = DISEASE_CONFIGS[disease]['positive_label']
    pct = prob * 100
    
    if pct < 30: verdict = "LOW RISK"
    elif pct < 70: verdict = "MODERATE RISK"
    else: verdict = "HIGH RISK"
    
    report = f"==================================================\n"
    report += f"CLINICAL RISK ASSESSMENT REPORT\n"
    report += f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    report += f"Target Disease: {label}\n"
    report += f"==================================================\n\n"
    
    report += f"PREDICTION VERDICT: {verdict}\n"
    report += f"RISK PROBABILITY:   {pct:.1f}%\n\n"
    
    report += f"--- PATIENT CLINICAL DATA ---\n"
    for k, v in patient.items():
        report += f"{k.ljust(20)} : {v}\n"
        
    report += f"\n==================================================\n"
    report += f"Generated by Explainable ML Clinical Pipeline\n"
    return report


# ─────────────────────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────────────────────
def main():
    render_header()

    # --- SIDEBAR FOR MODEL SELECTION ---
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        disease_display_name = st.selectbox(
            "**Select Disease Risk Model**",
            ["Diabetes", "Cardiovascular Disease"]
        )
        disease = "diabetes" if disease_display_name == "Diabetes" else "cardiovascular"
        
        st.markdown("---")
        with st.expander("ℹ️ Advanced Details & Disclaimers"):
            st.info("This system provides Explainable AI predictions intended for clinical decision support. It is not a substitute for professional medical diagnosis.")
            st.caption("Models were trained using strict anti-leakage preprocessing, SMOTE for class balance, and Bayesian Optimization (Optuna).")

    # --- LOAD MODEL ---
    model, scaler, X_train, feat_names = load_model_and_data(disease)

    if model is None:
        st.warning(f"⚠️ No trained model found for **{disease}**.", icon="🚨")
        st.code(f"python run_pipeline.py --disease {disease}", language="bash")
        return

    cfg = DISEASE_CONFIGS[disease]

    # --- MODERN GRID LAYOUT ---
    left_col, right_col = st.columns([1, 1.8], gap="large")

    with left_col:
        st.markdown(f"### 🩺 Clinical Inputs")
        st.caption("Change values here to perform real-time *What-If* analysis.")
        
        patient = {}
        # Render sliders instantly reacting to changes
        for feat in cfg["feature_columns"]:
            mn, mx, default = cfg["feature_ranges"][feat]
            desc = cfg["feature_descriptions"].get(feat, feat)

            if isinstance(mn, float) or isinstance(mx, float):
                patient[feat] = st.slider(
                    f"{feat}",
                    min_value=float(mn), max_value=float(mx),
                    value=float(default), step=0.01,
                    help=desc,
                )
            else:
                patient[feat] = st.slider(
                    f"{feat}",
                    min_value=int(mn), max_value=int(mx),
                    value=int(default), step=1,
                    help=desc,
                )
        
        # Prepare Feature Vector
        X_raw = np.array([[patient[f] for f in cfg["feature_columns"]]], dtype=np.float64)
        X_scaled = scaler.transform(X_raw) if scaler else X_raw
        
        # Inference
        prob = model.predict_proba(X_scaled)[0][1]
        
        # Export Button
        st.markdown("---")
        report_txt = create_patient_report(patient, prob, disease)
        st.download_button(
            label="📥 Download Patient Report",
            data=report_txt,
            file_name=f"patient_report_{disease}_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
            use_container_width=True,
            type="primary"
        )


    with right_col:
        st.markdown("### 📊 Prediction & Explanation")
        
        # Use tabs to clean up UI
        tab_pred, tab_shap, tab_lime, tab_metrics = st.tabs([
            "🎯 Risk Gauge", "🔍 SHAP Analysis", "🍋 LIME Analysis", "📈 Model Metrics"
        ])
        
        with tab_pred:
            render_plotly_gauge(prob, cfg["positive_label"])
            st.markdown(
                "**Real-Time What-If Analysis:** Drag the sliders on the left. The AI model "
                "instantly recalculates the probability, demonstrating how changes in the patient's "
                "lifestyle or medical metrics affect their overall risk level."
            )
            
        with tab_shap:
            st.caption("SHAP values show the exact impact of each feature on the model's prediction for this specific patient.")
            try:
                shap_exp = SHAPExplainer(model, X_train, feat_names, disease)
                
                # We can show a force plot or waterfall directly
                st.markdown("**Local Feature Impact (Force Plot)**")
                fig1 = shap_exp.plot_force_local(X_scaled, save=False, patient_id=0)
                st.pyplot(fig1, use_container_width=True)
                plt.close(fig1)
                
                st.markdown("**Waterfall Breakdown**")
                fig2 = shap_exp.plot_waterfall_local(X_scaled, save=False, patient_id=0)
                st.pyplot(fig2, use_container_width=True)
                plt.close(fig2)
                
            except Exception as e:
                st.error(f"SHAP Error: {e}")
                
        with tab_lime:
            st.caption("LIME approximates the model locally to provide human-readable feature bounds driving the risk.")
            try:
                lime_exp = LIMEExplainer(model, X_train, feat_names, disease_type=disease)
                
                fig = lime_exp.plot_lime_explanation(X_scaled, num_features=10, save=False, patient_id=0)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                
            except Exception as e:
                st.error(f"LIME Error: {e}")
                
        with tab_metrics:
            metrics = load_metrics(disease)
            if metrics:
                # We only kept XGBoost
                m = metrics.get("XGBoost")
                if m:
                    st.markdown("### XGBoost Test Set Performance")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Accuracy", f"{m['accuracy']:.2%}")
                    c2.metric("Precision", f"{m['precision']:.2%}")
                    c3.metric("Recall", f"{m['recall']:.2%}")
                    c4.metric("AUC-ROC", f"{m['auc_roc']:.2%}")
            else:
                st.info("No metrics file found.")

if __name__ == "__main__":
    main()
