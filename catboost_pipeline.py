from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.special import expit, logit
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = ROOT / "NRR .xlsx"
DEFAULT_MODEL_PATH = ROOT / "catboost_model.cbm"
DEFAULT_ARTIFACTS_PATH = ROOT / "catboost_artifacts.joblib"
DEFAULT_FEATURE_COLUMNS_PATH = ROOT / "feature_columns.pkl"

PREDICTION_COLUMN = "Predicted_FE"
TARGET_COLUMN = "FE"
FE_PERCENT_COLUMN = "FE\uff08%\uff09"
SECOND_METAL_COLUMN = "Second metal atomic number\uff08Z\uff09"
SURFACE_AREA_COLUMN = "Specific surface area(m\u00b2 g\u207b\u00b9)"
NITRATE_CONC_COLUMN = "NO3- concentration\uff08M\uff09"
CATALYST_LOADING_COLUMN = "catalyst loading(mg cm\u207b\u00b2)"
NH3_YIELD_COLUMN = "NH3 yield(\u03bcmolh-1cm-2)"
STABILITY_COLUMN = "stability\uff08h\uff09"

RAW_INPUT_COLUMNS = [
    "Catalyst name",
    "atomic-level structure",
    "Single and diatomic",
    "First metal atomic number(Z)",
    SECOND_METAL_COLUMN,
    "Metal molar ratio",
    SURFACE_AREA_COLUMN,
    "oxygen vacancies",
    "defect",
    NITRATE_CONC_COLUMN,
    "PH",
    "Reaction pathway",
    "Load type",
    CATALYST_LOADING_COLUMN,
    "Reactor type ",
    "ID/IG",
    "Apply potential(RHE)",
]

MODEL_INPUT_COLUMNS = [
    "atomic-level structure",
    "Single and diatomic",
    "First metal atomic number(Z)",
    SECOND_METAL_COLUMN,
    "oxygen vacancies",
    "defect",
    NITRATE_CONC_COLUMN,
    "PH",
    "Load type",
    CATALYST_LOADING_COLUMN,
    "Apply potential(RHE)",
]

OPTIONAL_COLUMNS = [
    TARGET_COLUMN,
    FE_PERCENT_COLUMN,
    NH3_YIELD_COLUMN,
    STABILITY_COLUMN,
    "Unnamed: 17",
    "Unnamed: 21",
]

COLUMN_ALIASES = {
    SECOND_METAL_COLUMN: ["Second metal atomic number(Z)"],
    NITRATE_CONC_COLUMN: ["NO3- concentration(M)"],
    SURFACE_AREA_COLUMN: ["Specific surface area(m2 g-1)"],
    CATALYST_LOADING_COLUMN: ["catalyst loading(mg cm-2)"],
    NH3_YIELD_COLUMN: ["NH3 yield(umolh-1cm-2)"],
    STABILITY_COLUMN: ["stability(h)"],
    "Reactor type ": ["Reactor type"],
    FE_PERCENT_COLUMN: ["FE(%)"],
}

STATIC_DROP_COLUMNS = [
    "Catalyst name",
    NH3_YIELD_COLUMN,
    STABILITY_COLUMN,
    SURFACE_AREA_COLUMN,
    "ID/IG",
    "Metal molar ratio",
    "Reaction pathway",
    "Reactor type ",
    "Unnamed: 17",
    "Unnamed: 21",
]

CATEGORICAL_COLUMNS = ["Load type", "Single and diatomic"]

TEXT_FIELDS = {"Catalyst name", "Load type", "Reactor type ", "ID/IG"}

NUMERIC_FIELDS = {
    "atomic-level structure",
    "First metal atomic number(Z)",
    SECOND_METAL_COLUMN,
    "Metal molar ratio",
    SURFACE_AREA_COLUMN,
    "oxygen vacancies",
    "defect",
    NITRATE_CONC_COLUMN,
    "PH",
    "Reaction pathway",
    CATALYST_LOADING_COLUMN,
    "Apply potential(RHE)",
    TARGET_COLUMN,
    FE_PERCENT_COLUMN,
    NH3_YIELD_COLUMN,
    STABILITY_COLUMN,
}


@dataclass
class PredictorArtifacts:
    feature_columns: list[str]
    drop_columns: list[str]
    imputer: IterativeImputer
    fill_values: dict[str, float]
    categorical_columns: list[str]
    input_columns: list[str]
    field_options: dict[str, list[str]]
    metrics: dict[str, float]


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical
                break
    return df.rename(columns=rename_map)


def parse_ratio(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if text in {"", "/", "nan", "None"}:
        return np.nan
    if "/" in text:
        parts = text.split("/")
        if len(parts) == 2:
            try:
                return float(parts[0].strip()) / float(parts[1].strip())
            except (TypeError, ValueError, ZeroDivisionError):
                return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def normalize_single_diatomic(value: Any) -> str | float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text in {"", "nan", "None"}:
        return np.nan
    mapping = {
        "1": "Single",
        "1.0": "Single",
        "single": "Single",
        "2": "Diatomic",
        "2.0": "Diatomic",
        "diatomic": "Diatomic",
        "0": "Other",
        "0.0": "Other",
        "/": "Other",
        "other": "Other",
    }
    return mapping.get(text.lower(), text)


def normalize_text(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text in {"", "/", "nan", "None"}:
        return np.nan
    return text


def transform_fe(fe: np.ndarray | pd.Series, epsilon: float = 0.001) -> np.ndarray:
    fe_scaled = np.asarray(fe, dtype=float) / 100.0
    fe_clipped = np.clip(fe_scaled, epsilon, 1 - epsilon)
    return logit(fe_clipped)


def inverse_transform_fe(fe_transformed: np.ndarray | pd.Series) -> np.ndarray:
    fe_scaled = expit(np.asarray(fe_transformed, dtype=float))
    return fe_scaled * 100.0


def prepare_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = canonicalize_columns(df.copy())

    for column in RAW_INPUT_COLUMNS + OPTIONAL_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan

    ordered_columns = RAW_INPUT_COLUMNS + OPTIONAL_COLUMNS + [
        column for column in df.columns if column not in RAW_INPUT_COLUMNS + OPTIONAL_COLUMNS
    ]
    df = df.loc[:, ordered_columns]

    if "Load type" in df.columns:
        df["Load type"] = df["Load type"].apply(normalize_text)

    if "Single and diatomic" in df.columns:
        df["Single and diatomic"] = df["Single and diatomic"].apply(normalize_single_diatomic)

    if SECOND_METAL_COLUMN in df.columns:
        second_metal = df[SECOND_METAL_COLUMN].astype("object")
        second_metal = second_metal.mask(second_metal == "/", 0)
        df[SECOND_METAL_COLUMN] = second_metal.apply(lambda value: pd.to_numeric(value, errors="coerce"))

    if "Metal molar ratio" in df.columns:
        df["Metal molar ratio"] = df["Metal molar ratio"].apply(parse_ratio)

    for column in TEXT_FIELDS:
        if column in df.columns and column != "Load type":
            df[column] = df[column].apply(normalize_text)

    for column in NUMERIC_FIELDS:
        if column in df.columns and column != SECOND_METAL_COLUMN:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def build_training_matrix(df: pd.DataFrame, drop_columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    prepared = prepare_raw_dataframe(df)
    target = pd.to_numeric(prepared[TARGET_COLUMN], errors="coerce")
    valid_rows = target.notna()
    prepared = prepared.loc[valid_rows].copy()
    target = target.loc[valid_rows]

    X = prepared.drop(columns=[column for column in drop_columns if column in prepared.columns], errors="ignore")
    X = X.drop(columns=[TARGET_COLUMN, FE_PERCENT_COLUMN], errors="ignore")
    X = pd.get_dummies(
        X,
        columns=[column for column in CATEGORICAL_COLUMNS if column in X.columns],
        drop_first=False,
    )
    X = X.apply(pd.to_numeric, errors="coerce")

    if SECOND_METAL_COLUMN in X.columns:
        X[SECOND_METAL_COLUMN] = X[SECOND_METAL_COLUMN].fillna(0)

    return X, target


def fit_training_pipeline(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    artifacts_path: Path = DEFAULT_ARTIFACTS_PATH,
    feature_columns_path: Path = DEFAULT_FEATURE_COLUMNS_PATH,
) -> dict[str, float]:
    df = pd.read_excel(dataset_path)
    X, y = build_training_matrix(df, STATIC_DROP_COLUMNS)

    all_nan_columns = [column for column in X.columns if X[column].isna().all()]
    drop_columns = list(STATIC_DROP_COLUMNS)
    if all_nan_columns:
        drop_columns.extend([column for column in all_nan_columns if column not in drop_columns])
        X = X.drop(columns=all_nan_columns)

    imputer = IterativeImputer(max_iter=10, random_state=42, verbose=0)
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    fill_values = X_imputed.median(numeric_only=True).to_dict()

    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed,
        y,
        test_size=0.2,
        random_state=0,
    )
    y_train_transformed = transform_fe(y_train.values)
    y_test_transformed = transform_fe(y_test.values)

    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3,
        loss_function="RMSE",
        random_state=42,
        verbose=False,
    )
    model.fit(
        X_train,
        y_train_transformed,
        eval_set=(X_test, y_test_transformed),
        early_stopping_rounds=50,
        verbose=False,
    )
    model.save_model(model_path)

    test_predictions = inverse_transform_fe(model.predict(X_test))
    rmse = float(np.sqrt(np.mean((test_predictions - y_test.values) ** 2)))
    mae = float(np.mean(np.abs(test_predictions - y_test.values)))
    ss_res = float(np.sum((y_test.values - test_predictions) ** 2))
    ss_tot = float(np.sum((y_test.values - np.mean(y_test.values)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot else float("nan")

    prepared_inputs = prepare_raw_dataframe(df)
    field_options: dict[str, list[str]] = {}
    for column in ["Load type", "Single and diatomic"]:
        if column in prepared_inputs.columns:
            field_options[column] = sorted({str(value) for value in prepared_inputs[column].dropna().tolist()})

    artifacts = PredictorArtifacts(
        feature_columns=X_imputed.columns.tolist(),
        drop_columns=drop_columns,
        imputer=imputer,
        fill_values=fill_values,
        categorical_columns=[column for column in CATEGORICAL_COLUMNS if column in MODEL_INPUT_COLUMNS],
        input_columns=MODEL_INPUT_COLUMNS,
        field_options=field_options,
        metrics={"test_r2": r2, "test_rmse": rmse, "test_mae": mae},
    )
    joblib.dump(artifacts, artifacts_path)
    joblib.dump(X_imputed.columns.tolist(), feature_columns_path)
    return artifacts.metrics


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(model_path)
    return model


def load_artifacts(artifacts_path: Path = DEFAULT_ARTIFACTS_PATH) -> PredictorArtifacts:
    return joblib.load(artifacts_path)


class CatBoostPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, artifacts_path: Path = DEFAULT_ARTIFACTS_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"CatBoost model not found: {model_path}. Run train_catboost_model.py first.")
        if not artifacts_path.exists():
            raise FileNotFoundError(f"Artifacts not found: {artifacts_path}. Run train_catboost_model.py first.")
        self.model = load_model(model_path)
        self.artifacts = load_artifacts(artifacts_path)

    def build_feature_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = prepare_raw_dataframe(df)
        X = prepared.drop(columns=[column for column in self.artifacts.drop_columns if column in prepared.columns], errors="ignore")
        X = X.drop(columns=[TARGET_COLUMN, FE_PERCENT_COLUMN], errors="ignore")
        X = pd.get_dummies(
            X,
            columns=[column for column in self.artifacts.categorical_columns if column in X.columns],
            drop_first=False,
        )
        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.reindex(columns=self.artifacts.feature_columns)

        if SECOND_METAL_COLUMN in X.columns:
            X[SECOND_METAL_COLUMN] = X[SECOND_METAL_COLUMN].fillna(0)

        for column, fill_value in self.artifacts.fill_values.items():
            if column in X.columns:
                X[column] = X[column].fillna(fill_value)

        return X.fillna(0)

    def predict_array(self, df: pd.DataFrame) -> np.ndarray:
        X = self.build_feature_matrix(df)
        predictions = self.model.predict(X)
        return inverse_transform_fe(predictions)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        result = canonicalize_columns(df.copy())
        result[PREDICTION_COLUMN] = self.predict_array(result)
        return result

    def predict_one(self, record: dict[str, Any]) -> float:
        return float(self.predict_array(pd.DataFrame([record]))[0])

    def template_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(columns=self.artifacts.input_columns)

    def template_bytes(self) -> bytes:
        buffer = BytesIO()
        self.template_dataframe().to_excel(buffer, index=False)
        return buffer.getvalue()
