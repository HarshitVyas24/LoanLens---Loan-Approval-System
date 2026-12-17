import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LoanLens — Loan Approval Predictor", page_icon="🏦", layout="centered")
st.title("🏦 LoanLens — Loan Approval Predictor")
st.write("Enter applicant details below to predict loan eligibility.")

# Load saved artifacts
model = joblib.load("loan_model.pkl")
one_enc = joblib.load("ohe_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")
# Uncomment if you trained with StandardScaler:
# scaler = joblib.load("scaler.pkl")

col1, col2 = st.columns(2)

with col1:
    applicant_income = st.number_input("Applicant Income", min_value=0.0, value=10000.0, step=500.0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=2000.0, step=500.0)
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    dependents = st.number_input("Dependents", min_value=0, max_value=10, value=1)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=680)
    existing_loans = st.number_input("Existing Loans", min_value=0, max_value=20, value=1)
    dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=1.0, value=0.30, step=0.01)
    savings = st.number_input("Savings", min_value=0.0, value=10000.0, step=500.0)
    collateral_value = st.number_input("Collateral Value", min_value=0.0, value=20000.0, step=1000.0)

with col2:
    loan_amount = st.number_input("Loan Amount", min_value=0.0, value=20000.0, step=1000.0)
    loan_term = st.selectbox("Loan Term (months)", [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0], index=3)
    education_level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
    employment_status = st.selectbox("Employment Status", list(one_enc.categories_[0]))
    marital_status = st.selectbox("Marital Status", list(one_enc.categories_[1]))
    loan_purpose = st.selectbox("Loan Purpose", list(one_enc.categories_[2]))
    property_area = st.selectbox("Property Area", list(one_enc.categories_[3]))
    employer_category = st.selectbox("Employer Category", list(one_enc.categories_[4]))
    gender = st.selectbox("Gender", list(one_enc.categories_[5]))

if st.button("Predict Loan Approval", type="primary"):
    # Match LabelEncoder alphabetical mapping: Graduate -> 0, Not Graduate -> 1
    edu_encoded = 0 if education_level == "Graduate" else 1

    # Numeric + label-encoded DataFrame
    num_data = pd.DataFrame([{
        "Applicant_Income": float(applicant_income),
        "Coapplicant_Income": float(coapplicant_income),
        "Age": float(age),
        "Dependents": float(dependents),
        "Credit_Score": float(credit_score),
        "Existing_Loans": float(existing_loans),
        "DTI_Ratio": float(dti_ratio),
        "Savings": float(savings),
        "Collateral_Value": float(collateral_value),
        "Loan_Amount": float(loan_amount),
        "Loan_Term": float(loan_term),
        "Education_Level": edu_encoded,
    }])

    # One-hot encode categorical columns using the exact fitted encoder from your notebook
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

    # Combine and enforce exact column order expected by the model
    input_df = pd.concat([num_data, encoded_df], axis=1)
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Uncomment if you used StandardScaler:
    # input_df = scaler.transform(input_df)

    prediction = model.predict(input_df)[0]
    if prediction == 1:
        st.success("✅ Loan Approved!")
    else:
        st.error("❌ Loan Rejected.")