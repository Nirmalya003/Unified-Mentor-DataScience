
import streamlit as st
import pandas as pd
import joblib

# Load trained model
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "bank_churn_model.pkl")

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
scaler = artifact["scaler"]
feature_names = artifact["feature_names"]
numerical_features = artifact["numerical_features"]

# Page configuration
st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Bank Customer Churn Prediction")
st.write("Enter customer details to predict churn risk.")

# Customer input form
with st.form("customer_form"):

    st.subheader("Customer Information")

    credit_score = st.number_input(
        "Credit Score", 300, 900, 650
    )

    geography = st.selectbox(
        "Geography", ["France", "Germany", "Spain"]
    )

    gender = st.selectbox(
        "Gender", ["Female", "Male"]
    )

    age = st.number_input(
        "Age", 18, 100, 45
    )

    tenure = st.number_input(
        "Tenure (Years)", 0, 10, 5
    )

    balance = st.number_input(
        "Account Balance", min_value=0.0, value=120000.0
    )

    num_of_products = st.selectbox(
        "Number of Products", [1, 2, 3, 4]
    )

    has_cr_card = st.selectbox(
        "Has Credit Card?", ["Yes", "No"]
    )

    is_active_member = st.selectbox(
        "Is Active Member?", ["Yes", "No"]
    )

    estimated_salary = st.number_input(
        "Estimated Salary", min_value=0.0, value=85000.0
    )

    submit = st.form_submit_button("Predict Customer Churn")

# Generate prediction
if submit:

    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": 1 if has_cr_card == "Yes" else 0,
        "IsActiveMember": 1 if is_active_member == "Yes" else 0,
        "EstimatedSalary": estimated_salary,
        "Geography_Germany": 1 if geography == "Germany" else 0,
        "Geography_Spain": 1 if geography == "Spain" else 0,
        "Gender_Male": 1 if gender == "Male" else 0,
        "Year": 2025
    }])

    customer[numerical_features] = scaler.transform(
        customer[numerical_features]
    )

    customer = customer[feature_names]

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1] * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Predicted Churn: Yes")
    else:
        st.success("Predicted Churn: No")

    st.metric("Churn Probability", f"{probability:.2f}%")

    if probability < 30:
        st.success("Risk Category: Low")
    elif probability < 60:
        st.warning("Risk Category: Medium")
    else:
        st.error("Risk Category: High")

    st.progress(int(round(probability)))

    st.info(
        "This is a machine-learning estimate, not a guarantee."
    )
