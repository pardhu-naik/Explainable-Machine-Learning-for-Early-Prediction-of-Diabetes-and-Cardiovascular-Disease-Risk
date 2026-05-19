# Explainable Machine Learning for Early Prediction of Diabetes and Cardiovascular Disease Risk

> **AI-powered clinical decision support** with transparent, interpretable predictions using SHAP & LIME.

---

## 📁 Project Structure

```
├── config.py            # Central configuration (paths, features, ranges)
├── preprocess.py        # Data loading, imputation, scaling, SMOTE
├── train.py             # Model training with Optuna hyperparameter tuning
├── explain.py           # SHAP & LIME explainability layer
├── app.py               # Streamlit clinical dashboard
├── run_pipeline.py      # End-to-end pipeline runner
├── requirements.txt     # Python dependencies
├── data/                # Clinical datasets (auto-generated if empty)
├── models/              # Saved trained models & scalers
└── outputs/             # XAI plots & metrics reports
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

```bash
# Train for diabetes
python run_pipeline.py --disease diabetes

# Train for cardiovascular disease
python run_pipeline.py --disease cardiovascular

# Train both
python run_pipeline.py --disease all
```

### 3. Launch Dashboard

```bash
streamlit run app.py
```

## 🔬 Pipeline Overview

### Data Preprocessing (`preprocess.py`)
- **Iterative Imputation (MICE)**: Handles missing clinical values by modelling each incomplete feature as a function of other features.
- **StandardScaler**: Normalises continuous clinical variables (fit on training data only to prevent leakage).
- **SMOTE**: Synthetic Minority Over-sampling applied exclusively to training folds — prevents optimistic bias.

### Model Training (`train.py`)
- **Random Forest**: Robust ensemble of decision trees.
- **XGBoost**: Gradient boosting with regularisation.
- **HistGradientBoosting**: Scikit-learn's fastest gradient boosting (histogram-based).
- **Soft-Voting Ensemble**: Combines all three models for stabilised predictions.
- **Optuna**: Bayesian hyperparameter optimisation (80 trials per model).
- **Stratified 10-Fold CV**: SMOTE applied inside each fold for unbiased evaluation.

### Explainability (`explain.py`)
- **SHAP**: Global feature importance (beeswarm + bar) and local force/waterfall plots.
- **LIME**: Instance-level interpretable explanations for individual patients.

### Dashboard (`app.py`)
- Interactive sidebar for patient data input.
- Real-time risk prediction with probability display.
- SHAP and LIME visualisations embedded directly in the UI.

## 🧪 Datasets

If no CSV is found in `data/`, the pipeline auto-generates clinically realistic synthetic data based on:
- **Diabetes**: Pima Indians Diabetes Database distributions (8 features, ~35% prevalence)
- **CVD**: UCI Heart Disease / Framingham study distributions (11 features, ~45% prevalence)

To use your own data, place a CSV file in the `data/` folder named:
- `diabetes_data.csv` (with column `Outcome` as target)
- `cardiovascular_data.csv` (with column `HeartDisease` as target)

## 📊 Clinical Features

### Diabetes
| Feature | Description |
|---------|-------------|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (mg/dL) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-Hour serum insulin (μU/mL) |
| BMI | Body Mass Index (kg/m²) |
| DiabetesPedigreeFunction | Genetic diabetes risk score |
| Age | Patient age (years) |

### Cardiovascular Disease
| Feature | Description |
|---------|-------------|
| Age | Patient age (years) |
| Sex | Biological sex (1=Male, 0=Female) |
| ChestPainType | Chest pain classification (0–3) |
| RestingBP | Resting blood pressure (mm Hg) |
| Cholesterol | Serum cholesterol (mg/dL) |
| FastingBS | Fasting blood sugar > 120 mg/dL |
| RestingECG | Resting ECG results (0–2) |
| MaxHR | Max heart rate during stress test |
| ExerciseAngina | Exercise-induced angina (1/0) |
| Oldpeak | ST depression (exercise vs. rest) |
| ST_Slope | Peak exercise ST slope (0–2) |

## ⚙️ Tech Stack

| Component | Technology |
|-----------|------------|
| Data Processing | Pandas, NumPy, Scikit-learn |
| ML Models | Random Forest, XGBoost, HistGradientBoosting |
| Hyperparameter Tuning | Optuna (Bayesian TPE) |
| Class Balancing | SMOTE (imbalanced-learn) |
| Explainability | SHAP, LIME |
| Web Dashboard | Streamlit |
| Model Persistence | Joblib |

## 📜 License

This project is for educational and research purposes.
