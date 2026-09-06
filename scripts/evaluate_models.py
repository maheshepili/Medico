from __future__ import annotations

from pathlib import Path
import sys

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# TRAINING PIPELINE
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
# EVALUATION
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 1D - MODEL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load processed dataset
    # --------------------------------------------------------

    data = load_processed_data(DATA_PATH)

    print(f"\nDataset loaded: {len(data)} rows")
    print(f"Number of classes: {data['disease'].nunique()}")

    # --------------------------------------------------------
    # 2. Reproduce the exact train/test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = split_features_target(data)

    print(f"\nTraining rows: {len(X_train)}")
    print(f"Testing rows:  {len(X_test)}")

    # --------------------------------------------------------
    # 3. Train and evaluate each model
    # --------------------------------------------------------

    results = {}

    for name, estimator in MODELS.items():

        print("\n" + "-" * 70)
        print(f"MODEL: {name}")
        print("-" * 70)

        # Build a fresh preprocessing + model pipeline
        pipeline = build_pipeline(estimator)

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

        print(f"\nAccuracy:          {accuracy:.4f}")
        print(f"Macro Precision:   {precision:.4f}")
        print(f"Macro Recall:      {recall:.4f}")
        print(f"Macro F1:          {f1_macro:.4f}")
        print(f"Weighted F1:       {f1_weighted:.4f}")

        # ----------------------------------------------------
        # Classification report
        # ----------------------------------------------------

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                y_pred,
                zero_division=0,
            )
        )

        # ----------------------------------------------------
        # Confusion matrix
        # ----------------------------------------------------

        labels = sorted(y_test.unique())

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=labels,
        )

        print("Confusion Matrix:")
        print("Labels:")
        print(labels)
        print(cm)

    # ========================================================
    # COMPARISON
    # ========================================================

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        f"{'Model':<25}"
        f"{'Accuracy':>12}"
        f"{'Macro F1':>12}"
        f"{'Weighted F1':>14}"
    )

    print("-" * 70)

    for name, metrics in results.items():

        print(
            f"{name:<25}"
            f"{metrics['accuracy']:>12.4f}"
            f"{metrics['f1_macro']:>12.4f}"
            f"{metrics['f1_weighted']:>14.4f}"
        )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
