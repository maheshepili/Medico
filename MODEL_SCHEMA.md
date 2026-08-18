# Phase 1C Model Schema

## Target and prototype scope

- Target: `disease`
- Final classes: Asthma, Bronchitis, Common Cold, Diabetes, Eczema,
  Gastroenteritis, Hypertension, Influenza, Osteoarthritis, Osteoporosis,
  Pneumonia, Stroke.

This is a data-supported prototype scope: it retains disease classes with at
least five unambiguous records after exact-duplicate and conflicting-record
removal. The available dataset does not provide sufficient observations for the
remaining source classes. This threshold is not evidence of clinical
equivalence, diagnostic validity, or medical appropriateness.

## Raw inference inputs

| Feature | Type | Preprocessing |
| --- | --- | --- |
| `fever`, `cough`, `fatigue`, `difficulty_breathing`, `gender` | categorical | `OneHotEncoder(handle_unknown="ignore")` |
| `age`, `blood_pressure`, `cholesterol_level` | numeric | `StandardScaler` |

The complete raw input order is: `fever`, `cough`, `fatigue`,
`difficulty_breathing`, `age`, `gender`, `blood_pressure`,
`cholesterol_level`.

## Excluded fields

- `risk_level`: disease-derived annotation and target leakage.
- `outcome_variable`: undocumented and unavailable at prediction time.
- `age_scaled`, `bp_scaled`, `chol_scaled`: dataset-wide precomputed duplicate
  transformations that would leak information and duplicate raw inputs.

Future inference must provide only the raw inputs above. It must not fabricate
or manually supply excluded/engineered fields.

## Evaluation contract

`src.training_pipeline.split_features_target` uses a stratified 80/20 split
with `random_state=42` (68 training rows and 17 test rows). The returned raw
training data is the only input permitted to fit preprocessing. The fitted
preprocessor may then transform both training and test data; it must never fit
on all rows before the split. `build_pipeline` remains unfitted and requires a
Phase 1D caller to inject an estimator.
