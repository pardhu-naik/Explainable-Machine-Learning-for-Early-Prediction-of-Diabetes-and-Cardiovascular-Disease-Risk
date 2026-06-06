# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
Explainable AI (XAI) Module
============================
SHAP and LIME integration for transparent clinical predictions.

Clinical Relevance:
  Doctors and regulatory bodies (FDA, EMA) require interpretable
  predictions before adopting ML in clinical workflows.  SHAP and
  LIME answer the critical question: "WHY was this patient flagged
  as high-risk?" — enabling clinicians to verify that the model's
  reasoning aligns with established medical knowledge.

  • SHAP (SHapley Additive exPlanations): Game-theory-based method
    providing both global feature importance (which risk factors
    matter most across all patients) and local explanations (why
    THIS specific patient was flagged).

  • LIME (Local Interpretable Model-agnostic Explanations): Fits a
    simple interpretable model locally around a single prediction,
    showing which features pushed the prediction toward or away
    from high risk.
"""

import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend for Streamlit
import matplotlib.pyplot as plt

import joblib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import MODEL_DIR, OUTPUT_DIR, DISEASE_CONFIGS


#  SHAP EXPLANATIONS

class SHAPExplainer:
    """
    Wrapper around SHAP for clinical model explanations.
    Uses TreeExplainer for tree-based models (fastest), falls back
    to KernelExplainer for other model types.
    """

    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        feature_names: List[str],
        disease_type: str = "diabetes",
    ):
        self.model = model
        self.feature_names = feature_names
        self.disease_type = disease_type
        self.cfg = DISEASE_CONFIGS[disease_type]

        # Choose the right explainer
        try:
            # TreeExplainer is exact and fast for tree ensembles
            self.explainer = shap.TreeExplainer(model)
            self.explainer_type = "tree"
        except Exception:
            # KernelExplainer works for any model (slower)
            background = shap.kmeans(X_train, min(50, len(X_train)))
            self.explainer = shap.KernelExplainer(
                model.predict_proba, background,
            )
            self.explainer_type = "kernel"

    def get_shap_values(self, X: np.ndarray):
        """Compute SHAP values for given samples."""
        sv = self.explainer.shap_values(X)
        
        # 1. If it's a list, handle list-based binary output
        if isinstance(sv, list):
            if len(sv) == 2:
                return sv[1]   # positive-class SHAP values
            return sv[0] if len(sv) > 0 else sv
            
        # 2. If it's a numpy array, inspect its dimensions
        import numpy as np
        if isinstance(sv, np.ndarray):
            # Shape might be (n_samples, n_features, n_classes)
            if sv.ndim == 3 and sv.shape[2] == 2:
                return sv[:, :, 1]  # positive class
            # Shape might be (n_classes, n_samples, n_features)
            if sv.ndim == 3 and sv.shape[0] == 2:
                return sv[1]        # positive class
            # Shape might be (n_samples, n_features)
            return sv
            
        return sv

    #  Global Importance 
    def plot_global_importance(
        self, X: np.ndarray, max_display: int = 10, save: bool = True,
    ) -> plt.Figure:
        """
        SHAP Summary (beeswarm) plot — shows which clinical features
        have the largest impact across the entire patient cohort.

        Clinical Use: Identifies the top risk factors driving the
        model's decisions globally, e.g. "Glucose is the #1 driver
        of diabetes risk predictions."
        """
        sv = self.get_shap_values(X)
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            sv,
            X,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
        )
        plt.title(
            f"Global Feature Importance — {self.cfg['positive_label']} Prediction",
            fontsize=13, fontweight="bold", pad=12,
        )
        plt.tight_layout()
        if save:
            out = OUTPUT_DIR / f"{self.disease_type}_shap_global.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
            print(f"[INFO] SHAP global plot -> {out}")
        return fig

    def plot_bar_importance(
        self, X: np.ndarray, max_display: int = 10, save: bool = True,
    ) -> plt.Figure:
        """Mean absolute SHAP value bar chart."""
        sv = self.get_shap_values(X)
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            sv,
            X,
            feature_names=self.feature_names,
            plot_type="bar",
            max_display=max_display,
            show=False,
        )
        plt.title(
            f"Mean |SHAP| Feature Importance — {self.cfg['positive_label']}",
            fontsize=13, fontweight="bold", pad=12,
        )
        plt.tight_layout()
        if save:
            out = OUTPUT_DIR / f"{self.disease_type}_shap_bar.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
        return fig

    #  Local (patient-level) Explanation 
    def plot_force_local(
        self,
        X_instance: np.ndarray,
        save: bool = True,
        patient_id: int = 0,
    ) -> plt.Figure:
        """
        SHAP Force plot for a single patient.

        Clinical Use: Shows exactly which features pushed this
        patient's risk UP (red) or DOWN (blue). For example:
        "High Glucose (+0.32) and high BMI (+0.15) pushed the
        risk score up, while young Age (-0.08) pulled it down."
        """
        if X_instance.ndim == 1:
            X_instance = X_instance.reshape(1, -1)

        sv = self.get_shap_values(X_instance)[0]

        # Build a waterfall-style bar chart (more readable in Streamlit)
        fig, ax = plt.subplots(figsize=(10, 5))
        sorted_idx = np.argsort(np.abs(sv))[::-1]
        colors = ["#e74c3c" if v > 0 else "#3498db" for v in sv[sorted_idx]]
        bars = ax.barh(
            range(len(sv)),
            sv[sorted_idx],
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_yticks(range(len(sv)))
        ax.set_yticklabels(
            [self.feature_names[i] for i in sorted_idx], fontsize=10,
        )
        ax.invert_yaxis()
        ax.set_xlabel("SHAP Value (impact on prediction)", fontsize=11)
        ax.set_title(
            f"Patient #{patient_id} — Feature Contributions "
            f"({self.cfg['positive_label']} Risk)",
            fontsize=12, fontweight="bold",
        )
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")

        # Annotate bars with values
        for bar, val in zip(bars, sv[sorted_idx]):
            ax.text(
                bar.get_width() + 0.002 * np.sign(bar.get_width()),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                va="center", fontsize=8, color="#333",
            )
        plt.tight_layout()
        if save:
            out = OUTPUT_DIR / f"{self.disease_type}_shap_local_{patient_id}.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
        return fig

    def plot_waterfall_local(
        self,
        X_instance: np.ndarray,
        save: bool = True,
        patient_id: int = 0,
    ) -> plt.Figure:
        """SHAP waterfall plot for a single patient (native SHAP viz)."""
        if X_instance.ndim == 1:
            X_instance = X_instance.reshape(1, -1)

        sv = self.explainer(X_instance)
        fig, ax = plt.subplots(figsize=(10, 6))
        # Use Explanation object for waterfall
        if isinstance(sv, shap.Explanation):
            exp = sv[0]
            # For multi-output, select positive class
            if exp.values.ndim > 0 and len(exp.values.shape) > 1:
                exp = exp[:, 1]
            exp.feature_names = self.feature_names
        else:
            # Fallback: construct manually
            vals = self.get_shap_values(X_instance)[0]
            exp = shap.Explanation(
                values=vals,
                base_values=self.explainer.expected_value
                if isinstance(self.explainer.expected_value, float)
                else self.explainer.expected_value[1],
                data=X_instance[0],
                feature_names=self.feature_names,
            )
        shap.plots.waterfall(exp, max_display=10, show=False)
        plt.title(
            f"Patient #{patient_id} — Waterfall Explanation",
            fontsize=12, fontweight="bold", pad=10,
        )
        plt.tight_layout()
        if save:
            out = OUTPUT_DIR / f"{self.disease_type}_shap_waterfall_{patient_id}.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
        return fig


#  LIME EXPLANATIONS

class LIMEExplainer:
    """
    LIME explanations for individual patient predictions.

    Clinical Use: LIME perturbs the patient's feature values
    slightly and observes how the prediction changes, building a
    simple linear model locally. This lets a clinician see, e.g.,
    "If this patient's Glucose were 10 mg/dL lower, their risk
    would drop by 8 %."
    """

    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        feature_names: List[str],
        class_names: Optional[List[str]] = None,
        disease_type: str = "diabetes",
    ):
        cfg = DISEASE_CONFIGS[disease_type]
        self.model = model
        self.feature_names = feature_names
        self.disease_type = disease_type
        self.class_names = class_names or [
            cfg["negative_label"], cfg["positive_label"],
        ]

        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_names,
            class_names=self.class_names,
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )

    def explain_instance(
        self,
        X_instance: np.ndarray,
        num_features: int = 10,
    ):
        """
        Generate a LIME explanation for a single patient.
        Returns the LIME Explanation object.
        """
        if X_instance.ndim > 1:
            X_instance = X_instance.flatten()

        explanation = self.lime_explainer.explain_instance(
            X_instance,
            self.model.predict_proba,
            num_features=num_features,
            top_labels=1,
        )
        return explanation

    def plot_lime_explanation(
        self,
        X_instance: np.ndarray,
        num_features: int = 10,
        save: bool = True,
        patient_id: int = 0,
    ) -> plt.Figure:
        """
        LIME bar chart showing feature contributions for one patient.
        """
        explanation = self.explain_instance(X_instance, num_features)
        label = explanation.available_labels()[0]
        exp_list = explanation.as_list(label=label)

        features = [e[0] for e in exp_list]
        weights = [e[1] for e in exp_list]
        colors = ["#e74c3c" if w > 0 else "#3498db" for w in weights]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(range(len(features)), weights, color=colors, edgecolor="white")
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Feature Weight", fontsize=11)
        ax.set_title(
            f"LIME Explanation — Patient #{patient_id}",
            fontsize=12, fontweight="bold",
        )
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        plt.tight_layout()

        if save:
            out = OUTPUT_DIR / f"{self.disease_type}_lime_{patient_id}.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
        return fig

    def get_lime_html(
        self,
        X_instance: np.ndarray,
        num_features: int = 10,
    ) -> str:
        """Return LIME explanation as interactive HTML (for Streamlit)."""
        explanation = self.explain_instance(X_instance, num_features)
        return explanation.as_html()


#  CONVENIENCE LOADERS

def load_explainers(
    disease_type: str = "diabetes",
    X_train: np.ndarray = None,
    feature_names: List[str] = None,
) -> Tuple[Optional[SHAPExplainer], Optional[LIMEExplainer]]:
    """
    Load the best saved model and create SHAP + LIME explainers.
    """
    model_path = MODEL_DIR / f"{disease_type}_model.joblib"
    if not model_path.exists():
        print(f"[WARN] No trained model found at {model_path}")
        return None, None

    model = joblib.load(model_path)

    cfg = DISEASE_CONFIGS[disease_type]
    if feature_names is None:
        feature_names = cfg["feature_columns"]

    # For SHAP TreeExplainer we try without background data first
    shap_exp = SHAPExplainer(
        model, X_train if X_train is not None else np.zeros((1, len(feature_names))),
        feature_names, disease_type,
    )

    lime_exp = None
    if X_train is not None:
        lime_exp = LIMEExplainer(
            model, X_train, feature_names,
            disease_type=disease_type,
        )

    return shap_exp, lime_exp


#  CLI entry point — generate all explanation plots
if __name__ == "__main__":
    import argparse
    from preprocess import preprocess_pipeline

    parser = argparse.ArgumentParser(description="Generate XAI plots")
    parser.add_argument(
        "--disease", choices=["diabetes", "cardiovascular"],
        default="diabetes",
    )
    args = parser.parse_args()

    # Load preprocessed data
    data = preprocess_pipeline(args.disease, apply_smote=False)
    model = joblib.load(MODEL_DIR / f"{args.disease}_model.joblib")

    # SHAP
    shap_exp = SHAPExplainer(
        model, data["X_train"], data["feature_names"], args.disease,
    )
    shap_exp.plot_global_importance(data["X_test"][:200])
    shap_exp.plot_bar_importance(data["X_test"][:200])
    shap_exp.plot_force_local(data["X_test"][0], patient_id=0)
    shap_exp.plot_waterfall_local(data["X_test"][0], patient_id=0)

    # LIME
    lime_exp = LIMEExplainer(
        model, data["X_train"], data["feature_names"],
        disease_type=args.disease,
    )
    lime_exp.plot_lime_explanation(data["X_test"][0], patient_id=0)

    print(f"\n✅ All XAI plots generated in {OUTPUT_DIR}")
