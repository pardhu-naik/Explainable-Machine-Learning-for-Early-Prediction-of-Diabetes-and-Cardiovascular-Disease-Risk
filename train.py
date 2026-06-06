# -*- coding: utf-8 -*-
import sys, io
if hasattr(sys.stdout, 'buffer') and not isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
Model Training & Optimisation Module
=====================================
Trains Random Forest, XGBoost, and HistGradientBoosting classifiers
with aggressive Optuna-based Bayesian hyperparameter optimisation and
rigorous Stratified K-Fold cross-validation.

Clinical Relevance:
  • Ensemble tree methods (RF, XGBoost, HGBT) excel on heterogeneous
    clinical tabular data because they handle non-linear interactions
    between risk factors (e.g., BMI × Age × Glucose) naturally.
  • Stratified K-Fold guarantees each fold preserves the disease
    prevalence ratio, yielding unbiased performance estimates.
  • SMOTE is applied inside each CV fold to prevent optimistic leakage.
  • A soft-voting ensemble of the top models further stabilises
    predictions — critical for clinical decision support.
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import json
import time
import numpy as np
import pandas as pd
import joblib
import optuna

from pathlib import Path
from typing import Dict, Any, List, Tuple

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

from config import (
    MODEL_DIR, OUTPUT_DIR, RANDOM_STATE,
    N_SPLITS, OPTUNA_N_TRIALS, OPTUNA_TIMEOUT,
)
from preprocess import preprocess_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


#  SMOTE-AWARE CROSS-VALIDATION SCORER

def smote_cv_score(
    model,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = N_SPLITS,
    apply_smote: bool = True
) -> float:
    """
    Stratified K-Fold with SMOTE applied only inside each training
    fold — the gold-standard approach for imbalanced clinical data.
    """
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE,
    )
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        if apply_smote:
            sm_enn = SMOTEENN(random_state=RANDOM_STATE)
            X_tr_res, y_tr_res = sm_enn.fit_resample(X_tr, y_tr)
        else:
            X_tr_res, y_tr_res = X_tr, y_tr

        model.fit(X_tr_res, y_tr_res)
        scores.append(accuracy_score(y_val, model.predict(X_val)))
    return float(np.mean(scores))


#  OPTUNA OBJECTIVES (one per algorithm family)

def _rf_objective(trial, X, y, apply_smote=True):
    """Bayesian search space for Random Forest."""
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 1200),
        max_depth=trial.suggest_int("max_depth", 5, 40),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None],
        ),
        bootstrap=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return smote_cv_score(RandomForestClassifier(**params), X, y, apply_smote=apply_smote)


def _xgb_objective(trial, X, y, apply_smote=True):
    """Bayesian search space for XGBoost."""
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 1200),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        learning_rate=trial.suggest_float("lr", 0.005, 0.3, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample", 0.5, 1.0),
        reg_alpha=trial.suggest_float("alpha", 1e-8, 10.0, log=True),
        reg_lambda=trial.suggest_float("lam", 1e-8, 10.0, log=True),
        min_child_weight=trial.suggest_int("mcw", 1, 10),
        gamma=trial.suggest_float("gamma", 0, 5),
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return smote_cv_score(XGBClassifier(**params), X, y, apply_smote=apply_smote)


def _hgb_objective(trial, X, y, apply_smote=True):
    """Bayesian search space for HistGradientBoosting."""
    params = dict(
        max_iter=trial.suggest_int("max_iter", 200, 1500),
        max_depth=trial.suggest_int("max_depth", 3, 15),
        learning_rate=trial.suggest_float("lr", 0.005, 0.3, log=True),
        min_samples_leaf=trial.suggest_int("min_leaf", 5, 50),
        max_leaf_nodes=trial.suggest_int("max_leaf", 15, 127),
        l2_regularization=trial.suggest_float("l2", 1e-8, 10.0, log=True),
        random_state=RANDOM_STATE,
    )
    return smote_cv_score(HistGradientBoostingClassifier(**params), X, y, apply_smote=apply_smote)

def _lgbm_objective(trial, X, y, apply_smote=True):
    """Bayesian search space for LightGBM."""
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 1500),
        max_depth=trial.suggest_int("max_depth", 3, 15),
        learning_rate=trial.suggest_float("lr", 0.005, 0.3, log=True),
        num_leaves=trial.suggest_int("num_leaves", 20, 150),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample", 0.5, 1.0),
        reg_alpha=trial.suggest_float("alpha", 1e-8, 10.0, log=True),
        reg_lambda=trial.suggest_float("lam", 1e-8, 10.0, log=True),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1
    )
    return smote_cv_score(LGBMClassifier(**params), X, y, apply_smote=apply_smote)


def _catboost_objective(trial, X, y, apply_smote=True):
    """Bayesian search space for CatBoost."""
    params = dict(
        iterations=trial.suggest_int("iterations", 200, 1500),
        depth=trial.suggest_int("depth", 3, 10),
        learning_rate=trial.suggest_float("lr", 0.005, 0.3, log=True),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1e-8, 10.0, log=True),
        random_strength=trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 1.0),
        random_state=RANDOM_STATE,
        verbose=False,
        thread_count=-1
    )
    return smote_cv_score(CatBoostClassifier(**params), X, y, apply_smote=apply_smote)

#  TRAINING ORCHESTRATOR

def train_and_optimise(
    disease_type: str = "diabetes",
    data_path: str = None,
) -> Dict[str, Any]:
    """
    Full training pipeline:
      1. Preprocess data
      2. Tune each model family with Optuna
      3. Build soft-voting ensemble of the top models
      4. Evaluate on hold-out test set
      5. Persist best model, metrics, and artefacts
    """
    print("\n" + "-" * 65)
    print(f"  FINAL RESULTS - {disease_type.upper()}")
    print("-" * 65)

    #  1. Preprocess 
    apply_smote = (disease_type == "diabetes")
    data = preprocess_pipeline(disease_type, data_path, apply_smote=False)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    feat_names = data["feature_names"]

    #  2. Optuna studies 
    objectives = {
        "LightGBM": _lgbm_objective,
        "CatBoost": _catboost_objective,
        "XGBoost": _xgb_objective,
        "RandomForest": _rf_objective,
        "HistGradientBoosting": _hgb_objective,
    }

    best_models: Dict[str, Any] = {}
    best_scores: Dict[str, float] = {}

    for name, obj_fn in objectives.items():
        print(f"\n[TUNING] Optimising {name} ...")
        t0 = time.time()
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(
            lambda trial: obj_fn(trial, X_train, y_train, apply_smote=apply_smote),
            n_trials=OPTUNA_N_TRIALS,
            timeout=OPTUNA_TIMEOUT,
            show_progress_bar=True,
        )
        elapsed = time.time() - t0
        bp = study.best_params
        bs = study.best_value

        print(f"   [OK] Best CV Accuracy: {bs:.4f}  ({elapsed:.0f}s)")
        best_scores[name] = bs

        # Rebuild model with best hyperparameters
        if name == "RandomForest":
            model = RandomForestClassifier(
                n_estimators=bp["n_estimators"],
                max_depth=bp["max_depth"],
                min_samples_split=bp["min_samples_split"],
                min_samples_leaf=bp["min_samples_leaf"],
                max_features=bp["max_features"],
                random_state=RANDOM_STATE, n_jobs=-1,
            )
        elif name == "XGBoost":
            model = XGBClassifier(
                n_estimators=bp["n_estimators"],
                max_depth=bp["max_depth"],
                learning_rate=bp["lr"],
                subsample=bp["subsample"],
                colsample_bytree=bp["colsample"],
                reg_alpha=bp["alpha"],
                reg_lambda=bp["lam"],
                min_child_weight=bp["mcw"],
                gamma=bp["gamma"],
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=RANDOM_STATE, n_jobs=-1,
            )
        elif name == "LightGBM":
            model = LGBMClassifier(
                n_estimators=bp["n_estimators"],
                max_depth=bp["max_depth"],
                learning_rate=bp["lr"],
                num_leaves=bp["num_leaves"],
                min_child_samples=bp["min_child_samples"],
                subsample=bp["subsample"],
                colsample_bytree=bp["colsample"],
                reg_alpha=bp["alpha"],
                reg_lambda=bp["lam"],
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            )
        elif name == "CatBoost":
            model = CatBoostClassifier(
                iterations=bp["iterations"],
                depth=bp["depth"],
                learning_rate=bp["lr"],
                l2_leaf_reg=bp["l2_leaf_reg"],
                random_strength=bp["random_strength"],
                bagging_temperature=bp["bagging_temperature"],
                random_state=RANDOM_STATE, verbose=False, thread_count=-1,
            )
        else:
            model = HistGradientBoostingClassifier(
                max_iter=bp["max_iter"],
                max_depth=bp["max_depth"],
                learning_rate=bp["lr"],
                min_samples_leaf=bp["min_leaf"],
                max_leaf_nodes=bp["max_leaf"],
                l2_regularization=bp["l2"],
                random_state=RANDOM_STATE,
            )

        # Final fit on full training set
        if apply_smote:
            sm_enn = SMOTEENN(random_state=RANDOM_STATE)
            X_res, y_res = sm_enn.fit_resample(X_train, y_train)
        else:
            X_res, y_res = X_train, y_train
        model.fit(X_res, y_res)
        best_models[name] = model

    #  3. Build Ensembles (Voting & Stacking)
    print("\n[ENSEMBLE] Building Voting Classifier ...")
    estimators = [(name, model) for name, model in best_models.items()]
    ensemble = VotingClassifier(estimators=estimators, voting="soft")
    
    if apply_smote:
        sm_enn = SMOTEENN(random_state=RANDOM_STATE)
        X_res, y_res = sm_enn.fit_resample(X_train, y_train)
    else:
        X_res, y_res = X_train, y_train
    ensemble.fit(X_res, y_res)
    best_models["Ensemble"] = ensemble
    print("   [OK] Voting Ensemble built and fitted.")

    print("\n[ENSEMBLE] Building Stacking Classifier ...")
    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(random_state=RANDOM_STATE),
        cv=5,
        n_jobs=-1
    )
    stacking.fit(X_res, y_res)
    best_models["Stacking"] = stacking
    print("   [OK] Stacking Ensemble built and fitted.")

    #  4. Evaluate models on hold-out test set 
    print("\n" + "-" * 65)
    print("  HOLD-OUT TEST SET EVALUATION")
    print("-" * 65)

    results: Dict[str, Dict[str, float]] = {}
    for name, model in best_models.items():
        y_pred = model.predict(X_test)
        y_prob = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else y_pred.astype(float)
        )
        metrics = {
            "accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
            "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
            "auc_roc":   round(roc_auc_score(y_test, y_prob), 4),
        }
        results[name] = metrics
        print(
            f"  {name:30s}  Acc={metrics['accuracy']:.4f}  "
            f"AUC={metrics['auc_roc']:.4f}  F1={metrics['f1']:.4f}"
        )

    #  5. Select and persist the champion model based on hold-out accuracy
    champion_name = max(results, key=lambda k: results[k]["accuracy"])

    champion_model = best_models[champion_name]

    model_path = MODEL_DIR / f"{disease_type}_model.joblib"
    joblib.dump(champion_model, model_path)
    print(f"\n[BEST] Champion: {champion_name} -> saved to {model_path}")

    # Save metrics report
    report_path = OUTPUT_DIR / f"{disease_type}_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[REPORT] Metrics report -> {report_path}")

    # Print detailed classification report for champion
    y_pred_champ = champion_model.predict(X_test)
    print(f"\n{'-'*65}")
    print(f"  DETAILED REPORT - {champion_name}")
    print(f"{'-'*65}")
    print(classification_report(y_test, y_pred_champ, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_champ))

    return {
        "champion_name": champion_name,
        "champion_model": champion_model,
        "all_models": best_models,
        "results": results,
        "data": data,
    }


#  CLI entry point
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train & tune models")
    parser.add_argument(
        "--disease", choices=["diabetes", "cardiovascular"],
        default="diabetes",
    )
    parser.add_argument("--data-path", default=None)
    args = parser.parse_args()

    result = train_and_optimise(args.disease, args.data_path)
    print(f"\n[DONE] Training complete -- champion: {result['champion_name']}")
