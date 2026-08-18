"""Create the Phase 1C leakage-free disease-model dataset.

This is a deterministic preparation step, not model training.  It preserves the
source CSV and writes only derived artifacts under data/processed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Cleaned_Dataset.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_CSV = OUTPUT_DIR / "model_training_data.csv"
REPORT_JSON = OUTPUT_DIR / "model_training_data_report.json"

TARGET = "disease"
FEATURES = [
    "fever",
    "cough",
    "fatigue",
    "difficulty_breathing",
    "age",
    "gender",
    "blood_pressure",
    "cholesterol_level",
]
EXCLUDED_FEATURES = {
    "risk_level": "Disease-derived label annotation (target leakage).",
    "outcome_variable": "Undocumented Positive/Negative outcome; unavailable at prediction time.",
    "age_scaled": "Dataset-wide precomputed duplicate of age.",
    "bp_scaled": "Dataset-wide precomputed duplicate of blood_pressure.",
    "chol_scaled": "Dataset-wide precomputed duplicate of cholesterol_level.",
}
SUPPORT_THRESHOLDS = (1, 2, 3, 5)
SELECTED_MINIMUM_CLASS_SUPPORT = 5


def main() -> None:
    source = pd.read_csv(SOURCE)
    original_rows = len(source)

    # Exact copies are not independent observations and must not cross a split.
    deduplicated = source.drop_duplicates(keep="first").copy()
    duplicate_rows_removed = original_rows - len(deduplicated)

    # A disease target is ambiguous when the same pre-prediction input vector
    # occurs with more than one disease label.  Retain neither label rather than
    # arbitrarily choosing one or leaking a label-derived field into the model.
    label_counts = deduplicated.groupby(FEATURES, dropna=False)[TARGET].nunique()
    ambiguous_keys = label_counts[label_counts > 1]
    ambiguous_index = pd.MultiIndex.from_frame(ambiguous_keys.reset_index()[FEATURES])
    row_keys = pd.MultiIndex.from_frame(deduplicated[FEATURES])
    ambiguous_mask = row_keys.isin(ambiguous_index)
    ambiguous_groups = int(len(ambiguous_keys))
    ambiguous_rows_removed = int(ambiguous_mask.sum())
    unambiguous = deduplicated.loc[~ambiguous_mask, [TARGET, *FEATURES]].copy()

    support_rows = []
    for threshold in SUPPORT_THRESHOLDS:
        counts = unambiguous[TARGET].value_counts()
        eligible = counts[counts >= threshold]
        support_rows.append(
            {
                "minimum_samples_per_class": threshold,
                "classes": int(len(eligible)),
                "records": int(eligible.sum()),
            }
        )

    class_counts = unambiguous[TARGET].value_counts()
    final_classes = sorted(class_counts[class_counts >= SELECTED_MINIMUM_CLASS_SUPPORT].index.tolist())
    training_data = unambiguous.loc[unambiguous[TARGET].isin(final_classes), [TARGET, *FEATURES]]
    training_data = training_data.sort_values([TARGET, *FEATURES], kind="stable").reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_data.to_csv(OUTPUT_CSV, index=False)

    report = {
        "source": str(SOURCE.name),
        "original_rows": original_rows,
        "exact_duplicate_rows_removed": duplicate_rows_removed,
        "rows_after_exact_deduplication": int(len(deduplicated)),
        "ambiguous_feature_groups_removed": ambiguous_groups,
        "ambiguous_rows_removed": ambiguous_rows_removed,
        "rows_after_ambiguity_removal": int(len(unambiguous)),
        "support_thresholds": support_rows,
        "selected_minimum_class_support": SELECTED_MINIMUM_CLASS_SUPPORT,
        "model_training_rows": int(len(training_data)),
        "model_training_classes": final_classes,
        "model_training_class_counts": {
            label: int(count) for label, count in training_data[TARGET].value_counts().sort_index().items()
        },
        "features": FEATURES,
        "excluded_features": EXCLUDED_FEATURES,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
