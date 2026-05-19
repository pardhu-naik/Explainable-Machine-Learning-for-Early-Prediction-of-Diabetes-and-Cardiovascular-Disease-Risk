# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
Run Pipeline -- End-to-End Execution
=====================================
Single-command script that:
  1. Preprocesses data (with imputation & scaling)
  2. Trains & tunes all models (RF, XGBoost, HistGBT + Ensemble)
  3. Generates SHAP + LIME explanation plots
  4. Prints a summary report

Usage:
    python run_pipeline.py --disease diabetes
    python run_pipeline.py --disease cardiovascular
    python run_pipeline.py --disease all
"""

import argparse
import time
import sys
from pathlib import Path

from config import OUTPUT_DIR, MODEL_DIR


def run_for_disease(disease_type: str):
    """Run the full ML pipeline for one disease type."""
    print("\n" + "=" * 65)
    print(f"  RUNNING FULL PIPELINE: {disease_type.upper()}")
    print("=" * 65)

    t0 = time.time()

    # ── Step 1: Train (preprocessing is called internally) ───
    from train import train_and_optimise
    result = train_and_optimise(disease_type)

    # ── Step 2: Generate XAI Plots ───────────────────────────
    print("\n" + "-" * 65)
    print("  GENERATING EXPLAINABILITY PLOTS")
    print("-" * 65)

    from explain import SHAPExplainer, LIMEExplainer
    import joblib

    data = result["data"]
    model = result["champion_model"]

    # SHAP
    try:
        shap_exp = SHAPExplainer(
            model, data["X_train"], data["feature_names"], disease_type,
        )
        shap_exp.plot_global_importance(data["X_test"][:200])
        shap_exp.plot_bar_importance(data["X_test"][:200])
        shap_exp.plot_force_local(data["X_test"][0], patient_id=0)
        print("   [OK] SHAP plots generated")
    except Exception as e:
        print(f"   [WARN] SHAP plot error: {e}")

    # LIME
    try:
        lime_exp = LIMEExplainer(
            model, data["X_train"], data["feature_names"],
            disease_type=disease_type,
        )
        lime_exp.plot_lime_explanation(data["X_test"][0], patient_id=0)
        print("   [OK] LIME plots generated")
    except Exception as e:
        print(f"   [WARN] LIME plot error: {e}")

    elapsed = time.time() - t0
    print(f"\nPipeline completed in {elapsed:.0f}s")
    print(f"   Models   -> {MODEL_DIR}")
    print(f"   Plots    -> {OUTPUT_DIR}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run the full Explainable ML pipeline",
    )
    parser.add_argument(
        "--disease",
        choices=["diabetes", "cardiovascular", "all"],
        default="diabetes",
        help="Which disease pipeline to run",
    )
    args = parser.parse_args()

    diseases = (
        ["diabetes", "cardiovascular"]
        if args.disease == "all"
        else [args.disease]
    )

    for d in diseases:
        run_for_disease(d)

    print("\n" + "=" * 65)
    print("  ALL PIPELINES COMPLETE")
    print("  Launch the dashboard:")
    print("     streamlit run app.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
