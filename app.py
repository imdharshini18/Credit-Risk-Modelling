import streamlit as st
import joblib
import pandas as pd
from preprocessing import preprocess_data

model = joblib.load("credit_risk_model.pkl") #model saved in comparison
model_columns=joblib.load("feature_names.pkl") #feature names saved in comparison
st.set_page_config(page_title="Credit Risk Predictor", layout="centered")
st.title("💳 Credit Risk Prediction App")
st.write("Predict whether a customer is a Good or Bad credit risk.")

# USER INPUTS

age = st.slider("Age", 18, 75, 30)
duration = st.slider("Loan Duration (months)", 6, 72, 24)
credit_amount = st.number_input(
    "Credit Amount", min_value=1000, max_value=1000000, step=1000
)

sex = st.selectbox("Sex", ["male", "female"])
job = st.selectbox(
    "Job",
    [0, 1, 2, 3],
    format_func=lambda x: {
        0: "Unskilled (non-resident)",
        1: "Unskilled (resident)",
        2: "Skilled",
        3: "Highly skilled"
    }[x]
)

housing = st.selectbox("Housing", ["own", "rent", "free"])
checking = st.selectbox("Checking Account", ["little", "moderate", "rich"])
saving = st.selectbox("Saving Account", ["little", "moderate", "quite rich", "rich"])
purpose = st.selectbox(
    "Purpose of Loan",
    [
        "car",
        "furniture/equipment",
        "radio/TV",
        "domestic appliances",
        "repairs",
        "education",
        "business",
        "vacation/others"
    ]
)


# PREDICTION

if st.button("Predict Risk"):
    raw_input = pd.DataFrame([{
        "Age": age,
        "Duration": duration,
        "Credit amount": credit_amount,
        "Sex": 1 if sex == "male" else 0,
        "Job": job,
        "Housing": housing,
        "Saving accounts": saving,
        "Checking account": checking,
        "Purpose": purpose
    }])

    processed_input = preprocess_data(raw_input)
    processed_input = processed_input.reindex(
    columns=model_columns,
    fill_value=0)
    prob_good = model.predict_proba(processed_input)[0][1]
    prediction = "Good Risk ✅" if prob_good >= 0.6 else "Bad Risk ⚠️"
    st.subheader("Prediction Result")
    st.write(f"**Prediction:** {prediction}")
    st.write(f"**Probability of Good Risk:** {prob_good:.2f}")
