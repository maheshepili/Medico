"""Leakage-free pipeline factory for the Phase 1C model contract.

The factory deliberately does not choose or train a production classifier.
Phase 1D will supply an estimator and perform comparison/evaluation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "disease"
CATEGORICAL_FEATURES = [
    "fever",
    "cough",
    "fatigue",
    "difficulty_breathing",
    "gender",
]
NUMERIC_FEATURES = ["age", "blood_pressure", "cholesterol_level"]
FEATURES = [*CATEGORICAL_FEATURES[:4], *NUMERIC_FEATURES[:1], *CATEGORICAL_FEATURES[4:], *NUMERIC_FEATURES[1:]]
EXCLUDED_FEATURES = ["risk_level", "outcome_variable", "age_scaled", "bp_scaled", "chol_scaled"]
FINAL_CLASSES = (
    "Asthma",
    "Bronchitis",
    "Common Cold",
    "Diabetes",
    "Eczema",
    "Gastroenteritis",
    "Hypertension",
    "Influenza",
    "Osteoarthritis",
    "Osteoporosis",
    "Pneumonia",
    "Stroke",
)
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_processed_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the fixed Phase 1C raw-input dataset schema."""
    data = pd.read_csv(path)
    expected_columns = [TARGET_COLUMN, *FEATURES]
    if list(data.columns) != expected_columns:
        raise ValueError(f"Expected columns {expected_columns}, got {list(data.columns)}")
    if set(data[TARGET_COLUMN].unique()) != set(FINAL_CLASSES):
        raise ValueError("Processed dataset classes do not match the Phase 1C prototype scope.")
    return data


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split raw inputs reproducibly before any preprocessing is fitted."""
    X = data.loc[:, FEATURES].copy()
    y = data[TARGET_COLUMN].copy()
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted transformer; fit it only after splitting the data."""
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(estimator) -> Pipeline:
    """Wrap a caller-selected estimator with all raw-input preprocessing."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
