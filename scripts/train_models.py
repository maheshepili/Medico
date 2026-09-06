from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# PHASE 1C PIPELINE
# ============================================================

from src.training_pipeline import (
    build_pipeline,
    load_processed_data,
    split_features_target,
)


# ============================================================
# DATASET
# ============================================================

DATA_PATH = ROOT / "data" / "processed" / "model_training_data.csv"


# ============================================================
# MODEL CANDIDATES
# ============================================================

MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=2000,
        random_state=42,
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
    ),

    "gradient_boosting": GradientBoostingClassifier(
        random_state=42,
    ),
}


# ============================================================
# TRAIN MODELS
# ============================================================

def main():

    print("=" * 60)
    print("PHASE 1D — MODEL TRAINING")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Load processed dataset
    # --------------------------------------------------------

    data = load_processed_data(DATA_PATH)

    print(f"\nDataset loaded: {len(data)} rows")
    print(f"Number of classes: {data['disease'].nunique()}")

    # --------------------------------------------------------
    # 2. Split features and target
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = split_features_target(data)

    print(f"\nTraining rows: {len(X_train)}")
    print(f"Testing rows:  {len(X_test)}")

    # --------------------------------------------------------
    # 3. Train each model
    # --------------------------------------------------------

    trained_models = {}

    for name, estimator in MODELS.items():

        print("\n" + "-" * 60)
        print(f"Training: {name}")
        print("-" * 60)

        # Build a fresh pipeline for every model
        pipeline = build_pipeline(estimator)

        # Fit ONLY on training data
        pipeline.fit(X_train, y_train)

        trained_models[name] = pipeline

        print(f"✓ {name} trained successfully")

    # --------------------------------------------------------
    # 4. Finished
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ALL MODELS TRAINED SUCCESSFULLY")
    print("=" * 60)

    return trained_models


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()