"""Verify the Phase 1C data contract and preprocessing without fitting a model."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training_pipeline import (
    FEATURES,
    FINAL_CLASSES,
    TARGET_COLUMN,
    build_preprocessor,
    load_processed_data,
    split_features_target,
)


def main() -> None:
    data = load_processed_data(ROOT / "data" / "processed" / "model_training_data.csv")
    assert len(data) == 85
    assert list(data.columns) == [TARGET_COLUMN, *FEATURES]
    assert set(data[TARGET_COLUMN].unique()) == set(FINAL_CLASSES)

    X_train, X_test, y_train, y_test = split_features_target(data)
    preprocessor = build_preprocessor()
    transformed_train = preprocessor.fit_transform(X_train)
    transformed_test = preprocessor.transform(X_test)
    expected_width = len(preprocessor.get_feature_names_out())

    assert len(X_train) == len(y_train) == 68
    assert len(X_test) == len(y_test) == 17
    assert transformed_train.shape == (68, expected_width)
    assert transformed_test.shape == (17, expected_width)
    print(
        "PASS: raw-input preprocessing fit on 68 training rows and transformed "
        f"17 test rows into {expected_width} features; no estimator was fitted."
    )


if __name__ == "__main__":
    main()
