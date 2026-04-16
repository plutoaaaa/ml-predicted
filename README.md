# CatBoost FE Prediction App

This workspace includes a Streamlit app for FE prediction based on a CatBoost regressor trained from the local `NRR .xlsx` dataset.

## Files

- `train_catboost_model.py`: trains CatBoost and exports the model plus preprocessing artifacts.
- `catboost_pipeline.py`: shared preprocessing, model loading, batch prediction, and template generation.
- `app.py`: Streamlit web app with single-record and Excel batch prediction.
- `predict_test.py`: CLI batch prediction script for Excel files.

## Local Run

1. Train and export the model artifacts:

```powershell
python .\train_catboost_model.py
```

2. Start the web app:

```powershell
streamlit run .\app.py
```

3. Optional CLI batch prediction:

```powershell
python .\predict_test.py --test .\test.xlsx --out .\test_predicted_by_catboost.xlsx
```

## Streamlit Cloud Deployment

1. Push this folder to a Git repository.
2. In Streamlit Cloud, create a new app and set the main file path to `app.py`.
3. Ensure `requirements.txt` is detected at the repo root.
4. Commit these exported files after running the training script locally:
   - `catboost_model.cbm`
   - `catboost_artifacts.joblib`
   - `feature_columns.pkl`

## Active Inputs

The app and downloaded template expose only the features still used by the current CatBoost model:

- `atomic-level structure`
- `Single and diatomic`
- `First metal atomic number(Z)`
- `Second metal atomic number（Z）`
- `oxygen vacancies`
- `defect`
- `NO3- concentration（M）`
- `PH`
- `Load type`
- `catalyst loading(mg cm⁻²)`
- `Apply potential(RHE)`

Any deleted or legacy columns can still exist in uploaded files, but they are ignored by the inference pipeline.
