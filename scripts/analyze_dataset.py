from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# DATASET
# ============================================================

DATA_PATH = ROOT / "data" / "processed" / "model_training_data.csv"


# ============================================================
# ANALYSIS
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DIAGNOSTIC ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------------

    data = pd.read_csv(DATA_PATH)

    print(f"\nDataset: {DATA_PATH}")
    print(f"Total rows: {len(data)}")
    print(f"Total columns: {len(data.columns)}")

    # --------------------------------------------------------
    # 2. Disease class distribution
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("1. DISEASE CLASS DISTRIBUTION")
    print("-" * 70)

    class_counts = (
        data["disease"]
        .value_counts()
        .sort_index()
    )

    for disease, count in class_counts.items():
        print(f"{disease:<20} {count:>3} records")

    # --------------------------------------------------------
    # 3. Class distribution summary
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("2. CLASS DISTRIBUTION SUMMARY")
    print("-" * 70)

    print(f"Number of classes: {len(class_counts)}")
    print(f"Smallest class:    {class_counts.min()} records")
    print(f"Largest class:     {class_counts.max()} records")
    print(f"Mean per class:    {class_counts.mean():.2f}")
    print(f"Median per class:  {class_counts.median():.2f}")

    # --------------------------------------------------------
    # 4. Feature value distributions
    # --------------------------------------------------------

    features = [
        "fever",
        "cough",
        "fatigue",
        "difficulty_breathing",
        "age",
        "gender",
        "blood_pressure",
        "cholesterol_level",
    ]

    print("\n" + "-" * 70)
    print("3. FEATURE VALUE DISTRIBUTIONS")
    print("-" * 70)

    for feature in features:

        print(f"\n[{feature}]")

        counts = (
            data[feature]
            .value_counts(dropna=False)
            .sort_index()
        )

        for value, count in counts.items():
            print(f"  {str(value):<25} {count:>3}")

    # --------------------------------------------------------
    # 5. Feature patterns by disease
    # --------------------------------------------------------

    symptom_features = [
        "fever",
        "cough",
        "fatigue",
        "difficulty_breathing",
    ]

    print("\n" + "-" * 70)
    print("4. FEATURE PATTERNS BY DISEASE")
    print("-" * 70)

    # Convert Yes/No symptoms to 1/0 for analysis.
    symptom_data = data.copy()

    for feature in symptom_features:
        symptom_data[feature] = (
            symptom_data[feature]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("yes")
            .astype(int)
        )

    print("\nSymptom prevalence by disease (% of records with Yes):")

    symptom_by_disease = (
        symptom_data
        .groupby("disease")[symptom_features]
        .mean()
        .mul(100)
        .round(1)
    )

    print(symptom_by_disease.to_string())

    # --------------------------------------------------------
    # 6. Age by disease
    # --------------------------------------------------------

    print("\nAge statistics by disease:")

    age_by_disease = (
        data
        .groupby("disease")["age"]
        .agg(["count", "mean", "min", "max"])
        .round(1)
    )

    print(age_by_disease.to_string())

    # --------------------------------------------------------
    # 7. Gender by disease
    # --------------------------------------------------------

    print("\nGender distribution by disease:")

    gender_by_disease = (
        pd.crosstab(
            data["disease"],
            data["gender"],
            normalize="index",
        )
        .mul(100)
        .round(1)
    )

    print(gender_by_disease.to_string())

    # --------------------------------------------------------
    # 8. Blood pressure by disease
    # --------------------------------------------------------

    print("\nBlood pressure distribution by disease:")

    bp_by_disease = (
        pd.crosstab(
            data["disease"],
            data["blood_pressure"],
            normalize="index",
        )
        .mul(100)
        .round(1)
    )

    print(bp_by_disease.to_string())

    # --------------------------------------------------------
    # 9. Cholesterol by disease
    # --------------------------------------------------------

    print("\nCholesterol distribution by disease:")

    chol_by_disease = (
        pd.crosstab(
            data["disease"],
            data["cholesterol_level"],
            normalize="index",
        )
        .mul(100)
        .round(1)
    )

    print(chol_by_disease.to_string())

    # --------------------------------------------------------
    # 10. Repeated symptom patterns
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("5. IDENTICAL SYMPTOM PATTERNS")
    print("-" * 70)

    pattern_counts = (
        data
        .groupby(symptom_features)
        .size()
        .sort_values(ascending=False)
    )

    duplicate_patterns = pattern_counts[
        pattern_counts > 1
    ]

    print(
        f"\nNumber of repeated symptom patterns: "
        f"{len(duplicate_patterns)}"
    )

    if len(duplicate_patterns) > 0:

        print("\nRepeated patterns:")

        for pattern, count in duplicate_patterns.items():
            print(f"  {pattern} -> {count} records")

    # --------------------------------------------------------
    # 11. Shared symptom patterns
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("6. SYMPTOM PATTERNS SHARED BY MULTIPLE DISEASES")
    print("-" * 70)

    pattern_diseases = (
        data
        .groupby(symptom_features)["disease"]
        .agg(lambda values: sorted(set(values)))
    )

    conflicting_patterns = pattern_diseases[
        pattern_diseases.apply(len) > 1
    ]

    print(
        f"\nNumber of symptom patterns associated "
        f"with multiple diseases: {len(conflicting_patterns)}"
    )

    if len(conflicting_patterns) > 0:

        print("\nExamples:")

        for pattern, diseases in conflicting_patterns.items():

            count = pattern_counts.loc[pattern]

            print(
                f"  {pattern} "
                f"-> {count} records "
                f"-> {', '.join(diseases)}"
            )

    # --------------------------------------------------------
    # 12. Numeric feature ranges
    # --------------------------------------------------------

    numeric_features = [
        "age",
        "blood_pressure",
        "cholesterol_level",
    ]

    print("\n" + "-" * 70)
    print("7. NUMERIC FEATURE RANGES")
    print("-" * 70)

    for feature in numeric_features:

        series = pd.to_numeric(
            data[feature],
            errors="coerce",
        )

        print(
            f"{feature:<20} "
            f"min={series.min():.2f}, "
            f"max={series.max():.2f}, "
            f"mean={series.mean():.2f}, "
            f"std={series.std():.2f}"
        )

    # --------------------------------------------------------
    # 13. Missing values
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("8. MISSING VALUES")
    print("-" * 70)

    missing = data.isna().sum()

    if missing.sum() == 0:
        print("No missing values detected.")
    else:
        print(missing[missing > 0])

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DIAGNOSTIC ANALYSIS COMPLETE")
    print("=" * 70)


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()