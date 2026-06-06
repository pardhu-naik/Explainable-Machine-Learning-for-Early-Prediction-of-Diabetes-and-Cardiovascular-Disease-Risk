# -*- coding: utf-8 -*-
import sys, io
if hasattr(sys.stdout, 'buffer') and not isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
Data Preprocessing Module
=========================
Clinical data ingestion, imputation, scaling, and SMOTE balancing.

Clinical Relevance:
  • Missing values are endemic in clinical records (skipped labs, lost
    results). Iterative Imputation (MICE) models each incomplete feature
    as a function of other features, preserving inter-variable clinical
    correlations far better than naïve mean/median fill.
  • Class imbalance — healthy patients vastly outnumber diseased ones in
    population studies. SMOTE synthesises minority-class examples so the
    model does not learn to "always predict healthy."
  • SMOTE is applied ONLY to training folds to prevent optimistic data
    leakage, which is critical for valid clinical model evaluation.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

from config import (
    DATA_DIR, MODEL_DIR, RANDOM_STATE, TEST_SIZE, DISEASE_CONFIGS,
)


#  SYNTHETIC DATA GENERATORS

def generate_synthetic_diabetes_data(n_samples: int = 2000) -> pd.DataFrame:
    """
    Generate clinically realistic synthetic diabetes data modelled
    on the Pima Indians Diabetes Database distributions.
    """
    rng = np.random.RandomState(RANDOM_STATE)
    n_pos = int(n_samples * 0.35)
    n_neg = n_samples - n_pos

    def _feat(n, diabetic):
        if diabetic:
            return np.column_stack([
                rng.poisson(8.0, n).clip(5, 17),                   # Pregnancies (high)
                rng.normal(180, 10, n).clip(150, 200),             # Glucose (high)
                rng.normal(100, 10, n).clip(90, 130),              # BloodPressure (high)
                rng.normal(50, 10, n).clip(40, 100),               # SkinThickness (high)
                rng.normal(400, 50, n).clip(300, 850),             # Insulin (high)
                rng.normal(45, 5, n).clip(40, 70),                 # BMI (obese)
                rng.exponential(1.5, n).clip(1.0, 2.5),            # DiabetesPedigreeFunction (high)
                rng.normal(60, 5, n).clip(50, 81).astype(int),     # Age (older)
            ])
        return np.column_stack([
            rng.poisson(1.0, n).clip(0, 3),                        # Pregnancies (low)
            rng.normal(90, 10, n).clip(70, 110),                   # Glucose (normal)
            rng.normal(70, 5, n).clip(50, 80),                     # BloodPressure (normal)
            rng.normal(20, 5, n).clip(10, 30),                     # SkinThickness (normal)
            rng.normal(80, 20, n).clip(15, 120),                   # Insulin (normal)
            rng.normal(22, 3, n).clip(18, 26),                     # BMI (normal)
            rng.exponential(0.2, n).clip(0.08, 0.4),               # DiabetesPedigreeFunction (low)
            rng.normal(30, 5, n).clip(21, 40).astype(int),         # Age (younger)
        ])

    X = np.vstack([_feat(n_pos, True), _feat(n_neg, False)])
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])

    # Introduce ~5 % missing values encoded as 0 (Pima convention)
    mask = rng.random(X.shape) < 0.05
    mask[:, 0] = False   # Pregnancies — always recorded
    mask[:, 7] = False   # Age — always recorded
    X[mask] = 0

    cols = DISEASE_CONFIGS["diabetes"]["feature_columns"]
    df = pd.DataFrame(X, columns=cols)
    df["Outcome"] = y.astype(int)
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def generate_synthetic_cvd_data(n_samples: int = 2000) -> pd.DataFrame:
    """
    Generate synthetic CVD data based on UCI Heart Disease / Framingham
    feature distributions.
    """
    rng = np.random.RandomState(RANDOM_STATE)
    n_pos = int(n_samples * 0.45)
    n_neg = n_samples - n_pos

    def _feat(n, disease):
        if disease:
            return np.column_stack([
                rng.normal(65, 5, n).clip(55, 80).astype(int),      # age (older)
                rng.binomial(1, 0.5, n),                            # gender
                rng.normal(165, 10, n).clip(150, 190).astype(int),  # height
                rng.normal(90, 15, n).clip(70, 150).astype(int),    # weight (heavier)
                rng.normal(160, 10, n).clip(140, 200).astype(int),  # ap_hi (high bp)
                rng.normal(100, 10, n).clip(90, 120).astype(int),   # ap_lo (high bp)
                rng.choice([3], n),                                 # cholesterol (high)
                rng.choice([3], n),                                 # gluc (high)
                rng.binomial(1, 0.8, n),                            # smoke (yes)
                rng.binomial(1, 0.5, n),                            # alco
                rng.binomial(1, 0.1, n),                            # active (no)
            ])
        return np.column_stack([
            rng.normal(40, 5, n).clip(20, 50).astype(int),      # age (younger)
            rng.binomial(1, 0.5, n),                            # gender
            rng.normal(165, 10, n).clip(150, 190).astype(int),  # height
            rng.normal(65, 10, n).clip(50, 90).astype(int),     # weight (normal)
            rng.normal(110, 10, n).clip(90, 125).astype(int),   # ap_hi (normal bp)
            rng.normal(70, 5, n).clip(60, 85).astype(int),      # ap_lo (normal bp)
            rng.choice([1], n),                                 # cholesterol (normal)
            rng.choice([1], n),                                 # gluc (normal)
            rng.binomial(1, 0.1, n),                            # smoke (no)
            rng.binomial(1, 0.2, n),                            # alco
            rng.binomial(1, 0.9, n),                            # active (yes)
        ])

    X = np.vstack([_feat(n_pos, True), _feat(n_neg, False)])
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])

    cols = DISEASE_CONFIGS["cardiovascular"]["feature_columns"]
    df = pd.DataFrame(X, columns=cols)
    df["cardio"] = y.astype(int)
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


#  DATA LOADING

def load_data(
    disease_type: str = "diabetes",
    data_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a clinical dataset from file or generate synthetic data.

    Priority: user path → data/ directory → synthetic generation.

    Clinical Note: In production this would interface with an EHR /
    clinical data warehouse via HL7-FHIR or similar.
    """
    cfg = DISEASE_CONFIGS[disease_type]

    if data_path and Path(data_path).exists():
        print(f"[INFO] Loading {disease_type} data from: {data_path}")
        return pd.read_csv(data_path, sep=';' if disease_type == 'cardiovascular' else ',')

    # Mapping disease to candidate filenames (new and old)
    file_mapping = {
        "diabetes": ["diabetes.csv", "diabetes_data.csv"],
        "cardiovascular": ["cardio_train.csv", "cardiovascular_data.csv"]
    }

    found_path = None
    for filename in file_mapping.get(disease_type, []):
        candidate = DATA_DIR / filename
        if candidate.exists():
            found_path = candidate
            break

    if found_path:
        print(f"[INFO] Loading {disease_type} data from: {found_path}")
        return pd.read_csv(found_path, sep=';' if disease_type == 'cardiovascular' else ',')

    # Fallback to generating synthetic data if no files exist
    default = DATA_DIR / f"{disease_type}_data.csv"
    print(f"[INFO] Generating synthetic {disease_type} data ...")
    gen = (generate_synthetic_diabetes_data if disease_type == "diabetes"
           else generate_synthetic_cvd_data)
    df = gen(n_samples=2000)
    df.to_csv(default, index=False)
    print(f"[INFO] Saved to {default}")
    return df


#  MISSING VALUE IMPUTATION

def handle_missing_values(
    df: pd.DataFrame,
    disease_type: str = "diabetes",
) -> pd.DataFrame:
    """
    Replace biologically impossible values with NaN, then apply
    Iterative Imputation (MICE).

    Clinical Relevance:
      A blood pressure or BMI of 0 is incompatible with life. Similarly, in the
      cardiovascular dataset, blood pressures like 16000 or heights like 55 cm
      are data-entry errors. We swap inverted BPs and treat outliers as missing
      values to be imputed.
    """
    df = df.copy()
    cfg = DISEASE_CONFIGS[disease_type]

    if disease_type == "diabetes":
        zero_missing = [
            "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
        ]
        for col in zero_missing:
            if col in df.columns:
                df[col] = df[col].replace(0, np.nan)
    elif disease_type == "cardiovascular":
        # Convert values to float for precise operations and to avoid pandas errors
        if "ap_hi" in df.columns:
            df["ap_hi"] = df["ap_hi"].astype(float).abs()
            # If ap_hi has a typo (e.g. 16000 or 1600), scale it back to normal range [80, 240]
            df.loc[df["ap_hi"] >= 3000, "ap_hi"] /= 100.0
            df.loc[df["ap_hi"] >= 300, "ap_hi"] /= 10.0
            df.loc[df["ap_hi"] < 40, "ap_hi"] *= 10.0
            # Replace remaining biologically impossible outliers with NaN for MICE imputation
            df.loc[(df["ap_hi"] < 80) | (df["ap_hi"] > 240), "ap_hi"] = np.nan

        if "ap_lo" in df.columns:
            df["ap_lo"] = df["ap_lo"].astype(float).abs()
            # Scale back typos in diastolic BP
            df.loc[df["ap_lo"] >= 3000, "ap_lo"] /= 100.0
            df.loc[df["ap_lo"] >= 300, "ap_lo"] /= 10.0
            df.loc[df["ap_lo"] < 30, "ap_lo"] *= 10.0
            df.loc[(df["ap_lo"] < 40) | (df["ap_lo"] > 150), "ap_lo"] = np.nan

        # Swap systolic and diastolic if they are inverted (data entry error)
        if "ap_hi" in df.columns and "ap_lo" in df.columns:
            swapped = df["ap_lo"] > df["ap_hi"]
            if swapped.any():
                df.loc[swapped, ["ap_hi", "ap_lo"]] = df.loc[swapped, ["ap_lo", "ap_hi"]].values

        # Treat extreme heights and weights as missing
        if "height" in df.columns:
            df.loc[(df["height"] < 120) | (df["height"] > 220), "height"] = np.nan
        if "weight" in df.columns:
            df.loc[(df["weight"] < 35) | (df["weight"] > 180), "weight"] = np.nan

    # Use raw features for imputation since engineered features are calculated later
    feature_cols = [c for c in cfg["raw_feature_columns"] if c in df.columns]
    imputer = IterativeImputer(
        max_iter=20,
        random_state=RANDOM_STATE,
        sample_posterior=False,
    )
    df[feature_cols] = imputer.fit_transform(df[feature_cols])
    print(f"[INFO] Cleaned and imputed missing values for {len(feature_cols)} features")
    return df


def engineer_features(df: pd.DataFrame, disease_type: str) -> pd.DataFrame:
    """
    Appends clinically relevant calculated and interaction features
    to the dataset to provide stronger signal to the estimators.
    """
    df = df.copy()
    if disease_type == "diabetes":
        # Insulin to Glucose ratio (avoiding division by zero)
        df["Insulin_Glucose_Ratio"] = df["Insulin"] / (df["Glucose"] + 1e-5)
        # Metabolic syndrome proxies and age interactions
        df["Age_BMI_Interaction"] = df["Age"] * df["BMI"]
        df["Glucose_Age_Interaction"] = df["Glucose"] * df["Age"]
        df["BMI_BP_Interaction"] = df["BMI"] * df["BloodPressure"]
        df["Adiposity_Index"] = df["SkinThickness"] / (df["BMI"] + 1e-5)
    elif disease_type == "cardiovascular":
        # Swap systolic and diastolic in case they are inverted (e.g. from user input in app)
        if "ap_hi" in df.columns and "ap_lo" in df.columns:
            swapped = df["ap_lo"] > df["ap_hi"]
            if swapped.any():
                df.loc[swapped, ["ap_hi", "ap_lo"]] = df.loc[swapped, ["ap_lo", "ap_hi"]].values

        # BMI = weight (kg) / (height (m) ^ 2)
        df["BMI"] = df["weight"] / ((df["height"] / 100.0) ** 2)
        # Pulse Pressure = Systolic BP - Diastolic BP
        df["PulsePressure"] = df["ap_hi"] - df["ap_lo"]
        # Mean Arterial Pressure (MAP) = Diastolic + (Pulse Pressure / 3)
        df["MeanArterialPressure"] = df["ap_lo"] + (df["ap_hi"] - df["ap_lo"]) / 3.0
        # Age in years instead of days
        df["Age_Years"] = df["age"] / 365.25
        # Hypertension stage binary indicator (systolic >= 130 or diastolic >= 80)
        df["Is_Hypertensive"] = ((df["ap_hi"] >= 130) | (df["ap_lo"] >= 80)).astype(int)
        # Cholesterol and glucose interaction
        df["Chol_Gluc_Interaction"] = df["cholesterol"] * df["gluc"]
    return df


#  FULL PREPROCESSING PIPELINE

def preprocess_pipeline(
    disease_type: str = "diabetes",
    data_path: Optional[str] = None,
    apply_smote: bool = True,
) -> Dict[str, Any]:
    """
    End-to-end preprocessing: load → impute → split → scale → SMOTE.

    Returns a dict with train / test arrays, scaler, and metadata.

    IMPORTANT: SMOTE is applied ONLY to the training set to prevent
    data leakage. The test set remains an unbiased estimate of
    real-world clinical performance.
    """
    cfg = DISEASE_CONFIGS[disease_type]

    # 1. Load
    df = load_data(disease_type, data_path)
    print(f"[INFO] Loaded {len(df)} samples, {df.shape[1]} columns")

    # 2. Impute missing values in raw features
    df = handle_missing_values(df, disease_type)

    # 2b. Clinical Feature Engineering
    df = engineer_features(df, disease_type)

    # 3. Separate features / target
    feature_cols = [c for c in cfg["feature_columns"] if c in df.columns]
    X = df[feature_cols].values
    y = df[cfg["target_column"]].values

    # 4. Train / test split (stratified to preserve class ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"[INFO] Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    # 5. Feature scaling (fit on train only — prevents leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Persist scaler for inference
    scaler_path = MODEL_DIR / f"{disease_type}_scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"[INFO] Scaler saved -> {scaler_path}")

    # 6. SMOTEENN — training set only
    if apply_smote:
        smote_enn = SMOTEENN(random_state=RANDOM_STATE)
        X_train, y_train = smote_enn.fit_resample(X_train, y_train)
        print(
            f"[INFO] SMOTEENN applied — training set resampled to "
            f"{X_train.shape[0]} samples (balanced)"
        )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_cols,
        "scaler": scaler,
        "disease_type": disease_type,
    }


#  CLI entry point
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess clinical data")
    parser.add_argument(
        "--disease", choices=["diabetes", "cardiovascular"],
        default="diabetes",
    )
    parser.add_argument("--data-path", default=None)
    args = parser.parse_args()

    result = preprocess_pipeline(args.disease, args.data_path)
    print(f"\n✅ Preprocessing complete for {args.disease}")
    print(f"   X_train shape: {result['X_train'].shape}")
    print(f"   X_test  shape: {result['X_test'].shape}")
