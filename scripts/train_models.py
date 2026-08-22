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