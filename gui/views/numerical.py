import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]


MODEL_DIR = ROOT / "part_a_numerical"

LR_PATH = MODEL_DIR / "insurance_model.pkl"
VOTING_PATH = MODEL_DIR / "insurance_voting_model.pkl"


st.title("Medical Insurance Charges Predictor")
st.write("Enter the patient's information to estimate the yearly insurance charges.")


@st.cache_resource
def load_artifacts(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# Each option: (file, name of the estimator inside the file or None for the whole model)
MODEL_OPTIONS = {}
if LR_PATH.exists():
    MODEL_OPTIONS["Linear Regression"] = (LR_PATH, None)
elif VOTING_PATH.exists():
    MODEL_OPTIONS["Linear Regression"] = (VOTING_PATH, "lr")
if VOTING_PATH.exists():
    # KNN is taken from inside the saved Voting Regressor (it is already trained)
    MODEL_OPTIONS["KNN"] = (VOTING_PATH, "knn")
    MODEL_OPTIONS["Voting Regressor (Linear Regression + KNN) - Best"] = (VOTING_PATH, None)

if not MODEL_OPTIONS:
    st.error(
        "No saved model found. Make sure insurance_model.pkl and "
        "insurance_voting_model.pkl are in the repository."
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Choose model", list(MODEL_OPTIONS.keys()))
    st.caption(
        "Linear Regression and KNN are the two separate models. The Voting "
        "Regressor combines them by averaging their predictions."
    )

model_path, estimator_name = MODEL_OPTIONS[model_name]
artifacts = load_artifacts(model_path)
preprocessor = artifacts["preprocessor"]
model = artifacts["model"]
if estimator_name is not None:
    model = model.named_estimators_[estimator_name]


def predict_charges(patient: pd.DataFrame) -> float:
    processed = preprocessor.transform(patient)
    return max(float(model.predict(processed)[0]), 0.0)


def bmi_category(value: float) -> str:
    if value < 18.5:
        return "Underweight"
    if value < 25:
        return "Normal"
    if value < 30:
        return "Overweight"
    return "Obese"


left, right = st.columns(2, gap="large")

with left:
    st.subheader("Patient information")
    with st.form("patient_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=28.5, step=0.1)
            children = st.number_input("Number of children", min_value=0, max_value=10, value=0, step=1)
        with c2:
            sex = st.selectbox("Sex", ["male", "female"])
            smoker = st.selectbox("Smoker", ["no", "yes"])
            region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

        submitted = st.form_submit_button("Predict")

with right:
    st.subheader("Result")

    if not submitted:
        with st.container(border=True):
            st.write("Fill in the form and press Predict to see the estimate here.")
    else:
        patient = pd.DataFrame(
            {
                "age": [age],
                "sex": [sex],
                "bmi": [bmi],
                "children": [children],
                "smoker": [smoker],
                "region": [region],
            }
        )
        prediction = predict_charges(patient)

        with st.container(border=True):
            st.metric("Predicted yearly charges", f"${prediction:,.2f}")
            st.metric("Approx. monthly", f"${prediction / 12:,.2f}")
            st.write(f"BMI category: **{bmi_category(bmi)}**")
        st.caption(f"Model used: {model_name}")

if submitted:
    st.divider()
    st.subheader("Effect of smoking on the estimate")
    st.write("Same patient, same model, only the smoker value is changed.")

    smoker_no = predict_charges(patient.assign(smoker="no"))
    smoker_yes = predict_charges(patient.assign(smoker="yes"))

    comparison = pd.DataFrame(
        {
            "Smoker": ["no", "yes"],
            "Predicted charges": [f"${smoker_no:,.2f}", f"${smoker_yes:,.2f}"],
        }
    )
    st.dataframe(comparison, hide_index=True)
    st.write(f"Difference: ${smoker_yes - smoker_no:+,.2f} per year")

    with st.expander("Input summary"):
        st.dataframe(patient, hide_index=True)
