"""
Configuration Module for Explainable ML Pipeline
=================================================
Central configuration for the diabetes and cardiovascular disease
prediction pipeline. All paths, feature definitions, and tuning
parameters are defined here for single-source-of-truth maintenance.
"""

import os
from pathlib import Path

# Project Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

for d in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
    d.mkdir(exist_ok=True)

# Reproducibility
RANDOM_STATE = 42

# Training Settings
N_SPLITS = 5            # Stratified K-Fold splits
TEST_SIZE = 0.20        # Hold-out test ratio
OPTUNA_N_TRIALS = 15    # Bayesian optimisation trials per model
OPTUNA_TIMEOUT = 120     # Max seconds per Optuna study

# Disease-Specific Feature Configurations
DISEASE_CONFIGS = {
    #  Diabetes (based on Pima Indians clinical study) 
    "diabetes": {
        "target_column": "Outcome",
        "raw_feature_columns": [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
        ],
        "feature_columns": [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
            "Insulin_Glucose_Ratio", "Age_BMI_Interaction", "Glucose_Age_Interaction",
            "BMI_BP_Interaction", "Adiposity_Index",
            "Log_Insulin", "Log_DPF", "Age_Bin", "BMI_Bin", "Pregnancies_Squared"
        ],
        "feature_descriptions": {
            "Pregnancies": "Number of pregnancies (gestational diabetes risk)",
            "Glucose": "Plasma glucose concentration (mg/dL) — 2-hr OGTT",
            "BloodPressure": "Diastolic blood pressure (mm Hg)",
            "SkinThickness": "Triceps skinfold thickness (mm) — body fat proxy",
            "Insulin": "2-Hour serum insulin (μU/mL)",
            "BMI": "Body Mass Index (kg/m²) — obesity metric",
            "DiabetesPedigreeFunction": "Genetic diabetes risk score (0-2.5)",
            "Age": "Patient age in years",
        },
        "feature_ranges": {
            # (min, max, default)
            "Pregnancies":              (0,    17,   3),
            "Glucose":                  (0,    200,  120),
            "BloodPressure":            (0,    130,  72),
            "SkinThickness":            (0,    100,  29),
            "Insulin":                  (0,    850,  80),
            "BMI":                      (0.0,  70.0, 32.0),
            "DiabetesPedigreeFunction": (0.05, 2.50, 0.47),
            "Age":                      (21,   81,   33),
        },
        "positive_label": "Diabetic",
        "negative_label": "Non-Diabetic",
    },
    #  Cardiovascular Disease (UCI / Framingham style) 
    "cardiovascular": {
        "target_column": "cardio",
        "raw_feature_columns": [
            "age", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active"
        ],
        "feature_columns": [
            "age", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active",
            "BMI", "PulsePressure", "MeanArterialPressure", "Age_Years",
            "Is_Hypertensive", "Chol_Gluc_Interaction",
            "Log_Cholesterol", "Log_Glucose", "Age_Bin", "BMI_Bin", "BP_Interaction"
        ],
        "feature_descriptions": {
            "age": "Patient age in days",
            "gender": "Biological sex (1=Women, 2=Men)",
            "height": "Height in cm",
            "weight": "Weight in kg",
            "ap_hi": "Systolic blood pressure (mmHg)",
            "ap_lo": "Diastolic blood pressure (mmHg)",
            "cholesterol": "Cholesterol (1: normal, 2: above normal, 3: well above normal)",
            "gluc": "Glucose (1: normal, 2: above normal, 3: well above normal)",
            "smoke": "Smoking (1=Yes, 0=No)",
            "alco": "Alcohol intake (1=Yes, 0=No)",
            "active": "Physical activity (1=Yes, 0=No)",
        },
        "feature_ranges": {
            "age":            (10000, 25000, 18000),
            "gender":         (1,    2,    1),
            "height":         (100,  250,  165),
            "weight":         (30.0, 200.0, 70.0),
            "ap_hi":          (60,   250,  120),
            "ap_lo":          (40,   150,  80),
            "cholesterol":    (1,    3,    1),
            "gluc":           (1,    3,    1),
            "smoke":          (0,    1,    0),
            "alco":           (0,    1,    0),
            "active":         (0,    1,    1),
        },
        "positive_label": "Heart Disease",
        "negative_label": "Healthy",
    },
}
