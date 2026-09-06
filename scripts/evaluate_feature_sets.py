from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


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
# FEATURE SETS
# ============================================================

FEATURE_SETS = {
    "symptoms_only": [
        "fever",
        "cough",
        "fatigue",
        "difficulty_breathing",
    ],

    "symptoms_plus_demographics": [
        "fever",
        "cough",
        "fatigue",
        "difficulty_breathing",
        "age",
        "gender",
    ],

    "all_current_features": [
        "fever",
        "cough",
        "fatigue",
        "difficulty_breathing",
        "age",
        "gender",
        "blood_pressure",
        "cholesterol_level",
    ],
}


# ============================================================
# PREPROCESSOR
# ============================================================

def build_feature_pipeline(features):

    categorical_features = [
        feature
        for feature in features
        if feature in [
            "fever",
            "cough",
            "fatigue",
            "difficulty_breathing",
            "gender",
        ]
    ]

    numeric_features = [
        feature
        for feature in features
        if feature in [
            "age",
            "blood_pressure",
            "cholesterol_level",
        ]
    ]

    transformers = []

    if categorical_features:

        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            )
        )

    if numeric_features:

        transformers.append(
            (
                "numeric",
                StandardScaler(),
                numeric_features,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FEATURE ABLATION EXPERIMENT")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------------

    data = pd.read_csv(DATA_PATH)

    print(f"\nDataset loaded: {len(data)} rows")
    print(f"Number of classes: {data['disease'].nunique()}")

    # --------------------------------------------------------
    # 2. Reproduce the SAME train/test split
    # --------------------------------------------------------

    from sklearn.model_selection import train_test_split

    X = data.drop(columns=["disease"])
    y = data["disease"]

    X_train_full, X_test_full, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"\nTraining rows: {len(X_train_full)}")
    print(f"Testing rows:  {len(X_test_full)}")

    results = {}

    # --------------------------------------------------------
    # 3. Evaluate each feature set
    # --------------------------------------------------------

    for name, features in FEATURE_SETS.items():

        print("\n" + "-" * 70)
        print(f"FEATURE SET: {name}")
        print("-" * 70)

        print("Features:")

        for feature in features:
            print(f"  - {feature}")

        X_train = X_train_full[features]
        X_test = X_test_full[features]

        pipeline = build_feature_pipeline(features)

        # Fit ONLY on training data
        pipeline.fit(X_train, y_train)

        # Predict ONLY on untouched test data
        y_pred = pipeline.predict(X_test)

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )

        f1_macro = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )

        f1_weighted = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0,
        )

        results[name] = {
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
        }

        print(f"\nAccuracy:        {accuracy:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall:    {recall:.4f}")
        print(f"Macro F1:        {f1_macro:.4f}")
        print(f"Weighted F1:     {f1_weighted:.4f}")

    # ========================================================
    # 4. Comparison
    # ========================================================

    print("\n" + "=" * 70)
    print("FEATURE SET COMPARISON")
    print("=" * 70)

    print(
        f"{'Feature Set':<32}"
        f"{'Accuracy':>12}"
        f"{'Macro F1':>12}"
        f"{'Weighted F1':>14}"
    )

    print("-" * 70)

    for name, metrics in results.items():

        print(
            f"{name:<32}"
            f"{metrics['accuracy']:>12.4f}"
            f"{metrics['f1_macro']:>12.4f}"
            f"{metrics['f1_weighted']:>14.4f}"
        )

    print("\n" + "=" * 70)
    print("FEATURE ABLATION COMPLETE")
    print("=" * 70)


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()