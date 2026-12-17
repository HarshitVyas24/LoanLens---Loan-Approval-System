import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LoanLens — Loan Approval Predictor", page_icon="🏦", layout="centered")
st.title("🏦 LoanLens — Loan Approval Predictor")
st.write("Enter applicant details below to predict loan eligibility.")

# Load saved artifacts
model = joblib.load("loan_model.pkl")
one_enc = joblib.load("ohe_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")
scaler = joblib.load("scaler.pkl")

col1, col2 = st.columns(2)

with col1:
    applicant_income = st.number_input("Applicant Income", min_value=1.0, value=10172.0, step=500.0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=1388.0, step=500.0)
    age = st.number_input("Age", min_value=18, max_value=100, value=41)
    dependents = st.number_input("Dependents", min_value=0, max_value=10, value=1)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=768)
    existing_loans = st.number_input("Existing Loans", min_value=0, max_value=20, value=4)
    dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=1.0, value=0.15, step=0.01)
    savings = st.number_input("Savings", min_value=0.0, value=8953.0, step=500.0)
    collateral_value = st.number_input("Collateral Value", min_value=0.0, value=24908.0, step=1000.0)

with col2:
    loan_amount = st.number_input("Loan Amount", min_value=0.0, value=20523.0, step=1000.0)
    loan_term = st.selectbox("Loan Term (months)", [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0], index=5)
    education_level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
    employment_status = st.selectbox("Employment Status", list(one_enc.categories_[0]))
    marital_status = st.selectbox("Marital Status", list(one_enc.categories_[1]))
    loan_purpose = st.selectbox("Loan Purpose", list(one_enc.categories_[2]))
    property_area = st.selectbox("Property Area", list(one_enc.categories_[3]))
    employer_category = st.selectbox("Employer Category", list(one_enc.categories_[4]))
    gender = st.selectbox("Gender", list(one_enc.categories_[5]))

if st.button("Predict Loan Approval", type="primary"):
    edu_encoded = 0 if education_level == "Graduate" else 1

    # Numeric + engineered features matching your notebook
    num_data = pd.DataFrame([{
        "Applicant_Income": float(applicant_income),
        "Coapplicant_Income": float(coapplicant_income),
        "Age": float(age),
        "Dependents": float(dependents),
        "Existing_Loans": float(existing_loans),
        "Savings": float(savings),
        "Collateral_Value": float(collateral_value),
        "Loan_Amount": float(loan_amount),
        "Loan_Term": float(loan_term),
        "Education_Level": edu_encoded,
        "DTI_Ratio_sq": float(dti_ratio) ** 2,
        "Credit_Score_sq": float(credit_score) ** 2,
        "Applicant_Income_log": np.log(float(applicant_income)),
    }])

    cat_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Employer_Category", "Gender"]
    cat_data = pd.DataFrame([{
        "Employment_Status": employment_status,
        "Marital_Status": marital_status,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Employer_Category": employer_category,
        "Gender": gender,
    }])
    encoded = one_enc.transform(cat_data[cat_cols])
    encoded_df = pd.DataFrame(encoded, columns=one_enc.get_feature_names_out(cat_cols))

    input_df = pd.concat([num_data, encoded_df], axis=1)
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]

    if prediction == 1:
        st.success(f"✅ Loan Approved! (Confidence: {proba[1]*100:.1f}%)")
    else:
        st.error(f"❌ Loan Rejected. (Approval Probability: {proba[1]*100:.1f}%)")