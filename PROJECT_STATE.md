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

---

## Phase 1B — Dataset Mapping and Leakage Investigation (2026-08-18)

### Dataset

- `Cleaned_Dataset.csv`: 349 rows; 14 columns; no missing values.
- Target: `disease`; 116 labels. Class counts range from 1 to 23: 61 labels have one record and 79 have at most two. The largest classes are Asthma (23), Stroke (16), Osteoporosis (14), and Diabetes/Hypertension/Migraine (10 each).
- Schema: `disease` (string); four Yes/No symptom fields; `age`, `blood_pressure`, and `cholesterol_level` (integer); `gender`, `outcome_variable`, and `risk_level` (string); and three float scaled fields.
- Quality: 49 exact duplicate rows. Excluding engineered/target fields, 105 rows occur in 45 feature-collision groups with different disease labels (up to four labels per feature vector). There is no patient identifier, so patient-level leakage cannot be assessed.

### Existing model and 116-vs-9 mapping

- `disease_encoder.pkl` classes: Asthma, Bronchitis, Diabetes, Hypertension, Influenza, Migraine, Osteoporosis, Other, Stroke.
- `best_model.pkl` is a scikit-learn 1.6.1 `Pipeline` (ColumnTransformer + RandomForestClassifier) expecting: `fever`, `cough`, `fatigue`, `difficulty_breathing`, `age`, `gender`, `blood_pressure`, `cholesterol_level`, `outcome_variable`, `risk_level`.
- Eight encoder labels occur in the CSV (99 rows total); `Other` does not occur. No source code, notebook, or documentation performs this selection or maps the remaining 108 CSV labels to `Other`.
- The only disease-training notebook reads the missing `Training.csv`, uses `prognosis`, LabelEncoder, and `train_test_split(test_size=0.3, random_state=20)` without stratification. It trains several classifiers, but it does not create the deployed artifacts. The recommendation notebook only vectorizes medicine text. **Original 9-class selection pipeline could not be reproduced from available artifacts.**

### Leakage and inference contract

| Feature | Leakage? | Evidence | Phase 1C action |
|---|---|---|---|
| `risk_level` | Critical target leakage | Constant within every one of the 116 disease labels; it is a disease-derived annotation, not a pre-prediction input. | Exclude from disease prediction. |
| `outcome_variable` | Post-outcome / inference mismatch | Meaning and provenance are undocumented; values are Positive/Negative in CSV, but the API fabricates integer `0`. | Exclude unless a documented, pre-prediction clinical definition and collection path are established. |
| `age_scaled`, `bp_scaled`, `chol_scaled` | Pre-split transformation leakage and duplicate features | Exact population-z-score transforms of their raw columns, calculated over all 349 rows; API incorrectly inserts raw values as their "scaled" values. Deployed model does not expect them. | Retain raw values only; fit scaling inside the training pipeline after split if a chosen model needs it. |
| Remaining clinical fields | No direct target derivation found | They are the candidate pre-prediction inputs, but data provenance is undocumented and 45 raw-feature groups carry conflicting disease labels. | Validate collection/source and use only after a defensible target scope is selected. |

### Training methodology audit

- The deployed model's original split, stratification, random seed, preprocessing fit scope, filtering, metrics, and model-selection method are not recorded and cannot be reproduced.
- The available notebook split is unstratified and its preprocessing/model results cannot be attributed to `best_model.pkl`.
- Any evaluation that split the current CSV after the global scaling or with its duplicates on both sides could be optimistic. Stratified holdout is infeasible for the current 116-label target because many classes have fewer than two records.

### Phase 1C recommendation

1. Do not infer or silently discard the 108 CSV labels absent from the encoder. Obtain or reconstruct a documented 9-class/`Other` mapping, or select a new supported target with explicit clinical justification.
2. Deduplicate before any split and address contradictory raw feature vectors; obtain substantially more records for every retained class.
3. Train a single leakage-free pipeline from raw, prediction-time inputs only; exclude `risk_level`, `outcome_variable`, and CSV-precomputed scaled columns.
4. Split before fitting preprocessing, use a documented stratified evaluation only after class support is adequate, and persist the model with its target encoder and input schema together.
5. Replace API fabrication of outcome/risk/scaled fields with validation against the saved pipeline contract before deployment.

---

## Phase 1C — Leakage-Free Preparation Contract (2026-08-18)

**Status: COMPLETE**

### Completed (no model training)

- Added `scripts/prepare_training_data.py`, a deterministic preparation step that removes exact duplicate rows, removes raw-feature vectors with conflicting disease labels, excludes leakage/inference-mismatched fields, and writes only derived artifacts under `data/processed/`.
- Added `src/training_pipeline.py`, an unfitted pipeline factory. It applies one-hot encoding and numeric scaling inside a `ColumnTransformer`; Phase 1D must choose an estimator and evaluate it only after an appropriate split.
- Generated `data/processed/model_training_data.csv` and `data/processed/model_training_data_report.json`. The derived dataset contains 85 rows across 12 classes with at least five unambiguous, deduplicated records each. It is a preparation artifact, not a trained or validated model.

### Python 3 / Pylance diagnostic audit

- `scripts/prepare_training_data.py` and `src/training_pipeline.py` contain no references to `basestring`, `long`, `unicode`, `unichr`, `file`, or `StringIO`; therefore none of the named diagnostics has a source line in either Phase 1C file and no Python 3 compatibility change was warranted.
- Both files pass Python 3.12 syntax compilation. The preparation module imports and runs successfully; the pipeline factory imports and constructs successfully when checked with the staged project dependencies (`scikit-learn 1.9.0`).
- The repository's configured `.venv` cannot be executed because its base interpreter at `C:\Users\mahes\AppData\Local\Programs\Python\Python312\python.exe` no longer exists. This is an environment repair item, not a source-code error. The workspace's bundled Python lacks scikit-learn unless the staged `.pipeline_runtime` dependencies are supplied.
- The only code-level `StringIO` hit relevant to the available dependencies is generated/vendor scikit-learn display code (`.pipeline_runtime/sklearn/utils/_repr_html/estimator.py`), which correctly imports it from `io`; it is unrelated to Phase 1C runtime behavior. Leave vendor/generated code unchanged.

### Finalization

- The processed dataset has 85 rows and 12 classes. Its class scope is a
  dataset-support criterion: retain classes with at least five unambiguous
  records after duplicate/conflict removal. This prototype threshold is not a
  clinical-validation, diagnostic-validity, medical-appropriateness, or
  equivalence claim. The retained classes are Asthma, Bronchitis, Common Cold,
  Diabetes, Eczema, Gastroenteritis, Hypertension, Influenza, Osteoarthritis,
  Osteoporosis, Pneumonia, and Stroke.
- `src/training_pipeline.py` provides a reproducible stratified 80/20 split of
  the processed raw data (68 train / 17 test, `random_state=42`) before any
  preprocessing. Its unfitted `Pipeline` contains raw categorical encoding and
  numeric scaling, so Phase 1D can fit preprocessing only on training data.
- `MODEL_SCHEMA.md` documents the target, class scope, input schema, excluded
  fields, preprocessing, and inference contract. The non-training smoke test
  `scripts/smoke_test_training_pipeline.py` passes.
- The `.venv` warning remains: its base interpreter no longer exists. Phase 1C
  verification uses the workspace Python with staged project dependencies;
  recreating the environment would require reinstalling dependencies and was
  not necessary for this phase.
