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

from config import (
    DATA_DIR, MODEL_DIR, RANDOM_STATE, TEST_SIZE, DISEASE_CONFIGS,
)


# ═══════════════════════════════════════════════════════════════
#  SYNTHETIC DATA GENERATORS
# ═══════════════════════════════════════════════════════════════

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
                rng.poisson(4.5, n).clip(0, 17),
                rng.normal(142, 30, n).clip(70, 200),
                rng.normal(75, 12, n).clip(40, 130),
                rng.normal(33, 10, n).clip(7, 100),
                rng.normal(180, 100, n).clip(15, 850),
                rng.normal(35, 7, n).clip(18, 70),
                rng.exponential(0.55, n).clip(0.08, 2.5),
                rng.normal(40, 12, n).clip(21, 81).astype(int),
            ])
        return np.column_stack([
            rng.poisson(2.5, n).clip(0, 13),
            rng.normal(110, 20, n).clip(44, 170),
            rng.normal(70, 10, n).clip(30, 110),
            rng.normal(27, 9, n).clip(0, 80),
            rng.normal(100, 70, n).clip(0, 500),
            rng.normal(30, 6, n).clip(15, 55),
            rng.exponential(0.35, n).clip(0.08, 2.0),
            rng.normal(30, 8, n).clip(21, 70).astype(int),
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
                rng.normal(58, 9, n).clip(28, 77).astype(int),
                rng.binomial(1, 0.75, n),
                rng.choice([0, 1, 2, 3], n, p=[.15, .15, .20, .50]),
                rng.normal(140, 18, n).clip(90, 200).astype(int),
                rng.normal(260, 55, n).clip(120, 600).astype(int),
                rng.binomial(1, 0.35, n),
                rng.choice([0, 1, 2], n, p=[.40, .45, .15]),
                rng.normal(130, 22, n).clip(60, 200).astype(int),
                rng.binomial(1, 0.55, n),
                rng.exponential(1.5, n).clip(0, 6.2),
                rng.choice([0, 1, 2], n, p=[.15, .55, .30]),
            ])
        return np.column_stack([
            rng.normal(48, 10, n).clip(28, 75).astype(int),
            rng.binomial(1, 0.55, n),
            rng.choice([0, 1, 2, 3], n, p=[.45, .25, .20, .10]),
            rng.normal(125, 14, n).clip(80, 175).astype(int),
            rng.normal(230, 40, n).clip(100, 450).astype(int),
            rng.binomial(1, 0.12, n),
            rng.choice([0, 1, 2], n, p=[.65, .25, .10]),
            rng.normal(155, 18, n).clip(80, 210).astype(int),
            rng.binomial(1, 0.15, n),
            rng.exponential(0.5, n).clip(0, 4.0),
            rng.choice([0, 1, 2], n, p=[.50, .35, .15]),
        ])

    X = np.vstack([_feat(n_pos, True), _feat(n_neg, False)])
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])

    cols = DISEASE_CONFIGS["cardiovascular"]["feature_columns"]
    df = pd.DataFrame(X, columns=cols)
    df["HeartDisease"] = y.astype(int)
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════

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

    default = DATA_DIR / f"{disease_type}_data.csv"
    if default.exists():
        print(f"[INFO] Loading {disease_type} data from: {default}")
        return pd.read_csv(default, sep=';' if disease_type == 'cardiovascular' else ',')

    print(f"[INFO] Generating synthetic {disease_type} data …")
    gen = (generate_synthetic_diabetes_data if disease_type == "diabetes"
           else generate_synthetic_cvd_data)
    df = gen(n_samples=2000)
    df.to_csv(default, index=False)
    print(f"[INFO] Saved to {default}")
    return df


# ═══════════════════════════════════════════════════════════════
#  MISSING VALUE IMPUTATION
# ═══════════════════════════════════════════════════════════════

def handle_missing_values(
    df: pd.DataFrame,
    disease_type: str = "diabetes",
) -> pd.DataFrame:
    """
    Replace biologically impossible zeros with NaN, then apply
    Iterative Imputation (MICE).

    Clinical Relevance:
      A blood pressure or BMI of 0 is incompatible with life — these are
      data-entry artefacts that must be treated as missing before
      imputation.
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

    feature_cols = [c for c in cfg["feature_columns"] if c in df.columns]
    imputer = IterativeImputer(
        max_iter=20,
        random_state=RANDOM_STATE,
        sample_posterior=False,
    )
    df[feature_cols] = imputer.fit_transform(df[feature_cols])
    print(f"[INFO] Imputed missing values for {len(feature_cols)} features")
    return df


# ═══════════════════════════════════════════════════════════════
#  FULL PREPROCESSING PIPELINE
# ═══════════════════════════════════════════════════════════════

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

    # 2. Impute
    df = handle_missing_values(df, disease_type)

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
    print(f"[INFO] Scaler saved → {scaler_path}")

    # 6. SMOTE — training set only
    if apply_smote:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(
            f"[INFO] SMOTE applied — training set resampled to "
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


# ─────────────────────────────────────────────────────────────
#  CLI entry point
# ─────────────────────────────────────────────────────────────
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
