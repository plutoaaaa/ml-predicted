import argparse
from pathlib import Path

import pandas as pd

from catboost_pipeline import CatBoostPredictor, DEFAULT_ARTIFACTS_PATH, DEFAULT_MODEL_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict FE for an Excel file using CatBoost.")
    parser.add_argument("--test", default="test.xlsx", help="Path to input Excel file")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to CatBoost model")
    parser.add_argument("--artifacts", default=str(DEFAULT_ARTIFACTS_PATH), help="Path to saved artifacts")
    parser.add_argument("--out", default="test_predicted_by_catboost.xlsx", help="Path to output Excel file")
    args = parser.parse_args()

    test_path = Path(args.test)
    out_path = Path(args.out)

    if not test_path.exists():
        raise FileNotFoundError(f"Required file not found: {test_path}")

    predictor = CatBoostPredictor(
        model_path=Path(args.model),
        artifacts_path=Path(args.artifacts),
    )
    df_test = pd.read_excel(test_path)
    result = predictor.predict_dataframe(df_test)
    result.to_excel(out_path, index=False)

    print(f"Input rows: {len(result)}")
    print(f"Output file: {out_path.resolve()}")
    print("CatBoost prediction summary:")
    print(result["Predicted_FE"].describe().to_string())


if __name__ == "__main__":
    main()
