from pathlib import Path

from catboost_pipeline import (
    DEFAULT_ARTIFACTS_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_FEATURE_COLUMNS_PATH,
    DEFAULT_MODEL_PATH,
    fit_training_pipeline,
)


def main() -> None:
    metrics = fit_training_pipeline(
        dataset_path=Path(DEFAULT_DATASET_PATH),
        model_path=Path(DEFAULT_MODEL_PATH),
        artifacts_path=Path(DEFAULT_ARTIFACTS_PATH),
        feature_columns_path=Path(DEFAULT_FEATURE_COLUMNS_PATH),
    )
    print(f"Saved model to: {DEFAULT_MODEL_PATH}")
    print(f"Saved artifacts to: {DEFAULT_ARTIFACTS_PATH}")
    print(f"Saved feature columns to: {DEFAULT_FEATURE_COLUMNS_PATH}")
    print("Validation metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
