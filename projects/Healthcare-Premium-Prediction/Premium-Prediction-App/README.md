# Health Insurance Premium Predictor

A Streamlit app that predicts the annual health insurance premium using the models
trained in the parent folder's notebooks.

## Run

From this folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

On macOS, XGBoost also needs `brew install libomp`.

## How it works

| Age | Model | Artifacts |
|---|---|---|
| 25 and under | Linear regression | `model_young`, `scaler_young` |
| Over 25 | XGBoost | `model_rest`, `scaler_rest` |

- `app.py`: the form
- `prediction_helper.py`: encoding, scaling and prediction
- `artifacts/`: copies of the saved models. Copy them again after retraining.

## Limits

- Genetical risk has no effect above age 25.
- For age 25 and under, at most 3 dependants are supported.
