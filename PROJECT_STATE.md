# MediCare AI — Project State

Last audited: 2026-08-17

## Current architecture

- Flask application: `app.py`; HTML templates: `templates/`.
- `/predict` accepts eight UI fields and calls `best_model.pkl`; it returns a disease, confidence, risk, and hard-coded treatment content.
- Persisted artifacts: `best_model.pkl`, `disease_encoder.pkl`, `medicine_database.pkl`, and `Cleaned_Dataset.csv`.
- No dependency manifest, database, authentication, tests, recommendation service modules, or migration setup is present.

## Dataset and model contract

- `Cleaned_Dataset.csv`: 349 rows, 14 columns, 116 `disease` labels. Features are symptom fields, age, gender, blood pressure, cholesterol, outcome, scaled numeric duplicates, and risk level.
- The scaled columns are exact transformations of their raw numeric counterparts. `risk_level` is constant per disease, so it is target-derived leakage if used to predict `disease`.
- 61 of 116 disease labels have only one row; stratified train/test evaluation for this target is not viable without consolidating labels or obtaining more data.
- `best_model.pkl`: scikit-learn 1.6.1 `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`) whose input feature names are exactly: `fever`, `cough`, `fatigue`, `difficulty_breathing`, `age`, `gender`, `blood_pressure`, `cholesterol_level`, `outcome_variable`, `risk_level`.
- `disease_encoder.pkl`: scikit-learn 1.6.1 `LabelEncoder` with 9 labels: Asthma, Bronchitis, Diabetes, Hypertension, Influenza, Migraine, Osteoporosis, Other, Stroke.
- The model's input artifact and encoder are incompatible with the 116-label CSV unless an unrecorded label-grouping process exists.

## Completed

- Phase 0 audit of application, saved artifacts, dataset schema, and notebooks.
- Confirmed notebook sources do not reproduce the deployed artifacts: the disease notebook references a missing `Training.csv`; the content-recommendation notebook references a missing `medicine.csv` and emits different artifact names.

## Known issues / safety risks

- `app.py` fabricates `outcome_variable` and `risk_level` at inference and adds three unneeded scaled columns. This is not a validated training/inference contract.
- The frontend lets users select RF/GB/LR, but the backend always loads and uses the single random-forest pipeline.
- The current app contains dose, duration, antibiotic, emergency, and prescription-like recommendations. It must be replaced with clearly informational, non-prescriptive decision-support content before production use.
- Installed bundled runtime lacks Flask, Flask-CORS, joblib, and scikit-learn, so the application and pickle artifacts cannot yet be executed or validated in this workspace runtime.
- No recorded train/test split, metrics, confusion matrix, feature importance, or model-selection evidence exists for the deployed model.

## API endpoints

- `GET /`, `/about`, `/contact`
- `GET /health`, `GET /models`
- `POST /predict` (unprotected; current request schema is UI-specific)

## Database schema / tests

- Not implemented. No tests found.

## Next action

1. Establish a reproducible Python environment pinned to scikit-learn 1.6.1 and audit whether source data supports the 9-class deployed target.
2. Define a leakage-free feature/target schema, retrain and measure models, then save one pipeline that accepts the API schema without fabricated fields.
3. Only after the prediction contract is validated, implement the database, authentication, and safety-first recommendation modules with tests.
