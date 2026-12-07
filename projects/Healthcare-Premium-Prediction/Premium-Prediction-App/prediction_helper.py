"""Turn form inputs into model features and predict the annual premium.

The encoding steps mirror ml_premium_prediction_young_with_gr.ipynb and
ml_premium_prediction_rest_with_gr.ipynb. Change them together.
"""
from pathlib import Path

import joblib
import pandas as pd

ARTIFACTS = Path(__file__).parent / "artifacts"

YOUNG_MAX_AGE = 25
YOUNG_MAX_DEPENDANTS = 3

RISK_SCORES = {
    "diabetes": 6,
    "heart disease": 8,
    "high blood pressure": 6,
    "thyroid": 5,
    "no disease": 0,
}
MAX_RISK_SCORE = 14  # heart disease (8) + diabetes or high blood pressure (6)

INSURANCE_PLANS = {"Bronze": 1, "Silver": 2, "Gold": 3}

# Allowed values for the one-hot encoded columns. The notebooks dropped one value
# per column (Female, Northeast, Married, ...): that baseline stays all zeros.
CATEGORIES = {
    "gender": ["Male", "Female"],
    "region": ["Northeast", "Northwest", "Southeast", "Southwest"],
    "marital_status": ["Unmarried", "Married"],
    "bmi_category": ["Normal", "Overweight", "Obesity", "Underweight"],
    "smoking_status": ["No Smoking", "Occasional", "Regular"],
    "employment_status": ["Salaried", "Self-Employed", "Freelancer"],
}


def _load(group):
    model = joblib.load(ARTIFACTS / f"model_{group}.joblib")
    scaling = joblib.load(ARTIFACTS / f"scaler_{group}.joblib")
    return model, scaling["scaler"], scaling["cols_to_scale"]


MODELS = {"young": _load("young"), "rest": _load("rest")}


def age_group(age):
    return "young" if age <= YOUNG_MAX_AGE else "rest"


def normalized_risk_score(medical_history):
    diseases = medical_history.lower().split(" & ")
    return sum(RISK_SCORES[d] for d in diseases) / MAX_RISK_SCORE


def build_features(inputs):
    """Return a one-row, scaled DataFrame in the model's column order."""
    model, scaler, cols_to_scale = MODELS[age_group(inputs["age"])]
    row: dict[str, float] = dict.fromkeys(model.feature_names_in_, 0)

    for column in ("age", "number_of_dependants", "income_lakhs", "genetical_risk"):
        row[column] = inputs[column]
    row["insurance_plan"] = INSURANCE_PLANS[inputs["insurance_plan"]]
    row["normalized_risk_score"] = normalized_risk_score(inputs["medical_history"])

    for column, allowed in CATEGORIES.items():
        # Without this check a typo would be priced as the baseline value.
        if inputs[column] not in allowed:
            raise ValueError(f"Unknown {column}: {inputs[column]!r}")
        dummy = f"{column}_{inputs[column]}"
        if dummy in row:
            row[dummy] = 1

    features = pd.DataFrame([row])
    # The scaler was fitted with income_level, which the models do not use.
    features["income_level"] = 0
    features[cols_to_scale] = scaler.transform(features[cols_to_scale])
    return features[list(model.feature_names_in_)]


def predict_premium(inputs):
    model = MODELS[age_group(inputs["age"])][0]
    return float(model.predict(build_features(inputs))[0])
