import streamlit as st

from prediction_helper import (
    CATEGORIES,
    INSURANCE_PLANS,
    YOUNG_MAX_AGE,
    YOUNG_MAX_DEPENDANTS,
    age_group,
    predict_premium,
)

MEDICAL_HISTORY = [
    "No Disease",
    "Diabetes",
    "High blood pressure",
    "Heart disease",
    "Thyroid",
    "Diabetes & High blood pressure",
    "Diabetes & Heart disease",
    "Diabetes & Thyroid",
    "High blood pressure & Heart disease",
]

MODEL_NAMES = {
    "young": f"linear regression (age {YOUNG_MAX_AGE} and under)",
    "rest": f"XGBoost (age over {YOUNG_MAX_AGE})",
}

st.set_page_config(page_title="Health Premium Predictor", page_icon="🏥", layout="wide")
st.title("Health Insurance Premium Predictor")

with st.form("premium_form"):
    left, middle, right = st.columns(3)

    with left:
        age = st.number_input("Age", min_value=18, max_value=72, value=30)
        number_of_dependants = st.number_input(
            "Number of dependants", min_value=0, max_value=5, value=0
        )
        income_lakhs = st.number_input(
            "Income (lakhs)", min_value=1, max_value=100, value=10
        )
        genetical_risk = st.number_input(
            "Genetical risk",
            min_value=0,
            max_value=5,
            value=0,
            help=f"Has no effect above age {YOUNG_MAX_AGE}: "
            "that model was trained with this value set to 0.",
        )

    with middle:
        insurance_plan = st.selectbox("Insurance plan", list(INSURANCE_PLANS))
        gender = st.selectbox("Gender", CATEGORIES["gender"])
        marital_status = st.selectbox("Marital status", CATEGORIES["marital_status"])
        region = st.selectbox("Region", CATEGORIES["region"])

    with right:
        bmi_category = st.selectbox("BMI category", CATEGORIES["bmi_category"])
        smoking_status = st.selectbox("Smoking status", CATEGORIES["smoking_status"])
        employment_status = st.selectbox("Employment status", CATEGORIES["employment_status"])
        medical_history = st.selectbox("Medical history", MEDICAL_HISTORY)

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    group = age_group(age)
    if group == "young" and number_of_dependants > YOUNG_MAX_DEPENDANTS:
        st.error(
            f"For age {YOUNG_MAX_AGE} and under, the model supports at most "
            f"{YOUNG_MAX_DEPENDANTS} dependants."
        )
    else:
        premium = predict_premium(
            {
                "age": age,
                "number_of_dependants": number_of_dependants,
                "income_lakhs": income_lakhs,
                "genetical_risk": genetical_risk,
                "insurance_plan": insurance_plan,
                "gender": gender,
                "marital_status": marital_status,
                "region": region,
                "bmi_category": bmi_category,
                "smoking_status": smoking_status,
                "employment_status": employment_status,
                "medical_history": medical_history,
            }
        )
        st.metric("Predicted annual premium", f"₹{premium:,.0f}")
        st.caption(f"Model used: {MODEL_NAMES[group]}")
