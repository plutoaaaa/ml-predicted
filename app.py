from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from catboost_pipeline import (
    CATALYST_LOADING_COLUMN,
    CatBoostPredictor,
    NITRATE_CONC_COLUMN,
    SECOND_METAL_COLUMN,
)


st.set_page_config(
    page_title="CatBoost FE Prediction",
    page_icon="FE",
    layout="wide",
)


@st.cache_resource
def load_predictor() -> CatBoostPredictor:
    return CatBoostPredictor()


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    df.to_excel(buffer, index=False)
    return buffer.getvalue()


def default_form_values() -> dict[str, str]:
    return {
        "atomic-level structure": "1",
        "Single and diatomic": "Single",
        "First metal atomic number(Z)": "",
        SECOND_METAL_COLUMN: "",
        "oxygen vacancies": "0",
        "defect": "0",
        NITRATE_CONC_COLUMN: "",
        "PH": "",
        "Load type": "",
        CATALYST_LOADING_COLUMN: "",
        "Apply potential(RHE)": "",
    }


def render_single_prediction(predictor: CatBoostPredictor) -> None:
    st.subheader("Single Prediction")
    st.caption("Only the retained features used by the current CatBoost model are exposed here.")

    defaults = default_form_values()
    options = predictor.artifacts.field_options

    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)
        record: dict[str, str] = {}

        with col1:
            record["atomic-level structure"] = st.text_input(
                "atomic-level structure",
                value=defaults["atomic-level structure"],
                help="Usually 0 or 1.",
            )
            record["Single and diatomic"] = st.selectbox(
                "Single and diatomic",
                options=options.get("Single and diatomic", ["Single", "Diatomic", "Other"]),
            )
            record["First metal atomic number(Z)"] = st.text_input(
                "First metal atomic number(Z)",
                value=defaults["First metal atomic number(Z)"],
            )
            record[SECOND_METAL_COLUMN] = st.text_input(
                SECOND_METAL_COLUMN,
                value=defaults[SECOND_METAL_COLUMN],
                help="Leave blank for single-atom catalysts.",
            )

        with col2:
            record["oxygen vacancies"] = st.text_input(
                "oxygen vacancies",
                value=defaults["oxygen vacancies"],
            )
            record["defect"] = st.text_input("defect", value=defaults["defect"])
            record[NITRATE_CONC_COLUMN] = st.text_input(
                NITRATE_CONC_COLUMN,
                value=defaults[NITRATE_CONC_COLUMN],
            )
            record["PH"] = st.text_input("PH", value=defaults["PH"])

        with col3:
            load_type_options = [""] + options.get("Load type", [])
            record["Load type"] = st.selectbox("Load type", options=load_type_options)
            record[CATALYST_LOADING_COLUMN] = st.text_input(
                CATALYST_LOADING_COLUMN,
                value=defaults[CATALYST_LOADING_COLUMN],
            )
            record["Apply potential(RHE)"] = st.text_input(
                "Apply potential(RHE)",
                value=defaults["Apply potential(RHE)"],
            )

        submitted = st.form_submit_button("Predict FE")

    if submitted:
        prediction = predictor.predict_one(record)
        st.success(f"Prediction complete: Predicted_FE = {prediction:.2f}")
        st.metric("Predicted_FE", f"{prediction:.2f}")


def render_batch_prediction(predictor: CatBoostPredictor) -> None:
    st.subheader("Batch Prediction")
    st.caption("Upload an .xlsx file. The output keeps original columns and appends Predicted_FE.")

    st.download_button(
        "Download template",
        data=predictor.template_bytes(),
        file_name="catboost_prediction_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    uploaded = st.file_uploader("Upload Excel file", type=["xlsx"])
    if not uploaded:
        return

    df = pd.read_excel(uploaded)
    st.write("Preview")
    st.dataframe(df.head(10), use_container_width=True)

    if st.button("Run batch prediction", type="primary"):
        result = predictor.predict_dataframe(df)
        st.success(f"Predicted {len(result)} rows.")
        st.dataframe(result.head(10), use_container_width=True)
        st.download_button(
            "Download predictions",
            data=dataframe_to_excel_bytes(result),
            file_name="catboost_predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def main() -> None:
    st.title("CatBoost FE Prediction App")
    st.write("Current deployed model: CatBoost")

    predictor = load_predictor()

    with st.expander("Active model inputs", expanded=False):
        st.code("\n".join(predictor.artifacts.input_columns))

    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])
    with tab1:
        render_single_prediction(predictor)
    with tab2:
        render_batch_prediction(predictor)


if __name__ == "__main__":
    main()
