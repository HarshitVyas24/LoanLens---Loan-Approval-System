import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from flask import Flask, jsonify, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# LOADING THE MODELS
model = joblib.load("loan_model.pkl")
encoder = joblib.load("ohe_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")
scaler = joblib.load("scaler.pkl")

#CATEGORICAL COLUMN HANDLING
cat_cols = list(encoder.feature_names_in_)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predictLoan():
    data = request.get_json()
    df = pd.DataFrame([data])

    # FEATURE ENGINEERING
    if "DTI_Ratio" in df.columns:
        df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
    if "Credit_Score" in df.columns:
        df["Credit_Score_sq"] = df["Credit_Score"] ** 2
    if "Applicant_Income" in df.columns:
        df["Applicant_Income_log"] = np.log1p(df["Applicant_Income"])

    # ENCODING THE ONEHOT ENCODER USING ONEHOTENCODING
    encoded = encoder.transform(df[cat_cols])
    encoded_cols = encoder.get_feature_names_out(cat_cols)
    encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)

    # COMBINING NUMERICAL AND CATEGORICAL COLUMNS
    df = pd.concat([df.drop(columns=cat_cols), encoded_df], axis=1)

    # Manually encode columns
    if "Education_Level" in df.columns:
        df["Education_Level"] = df["Education_Level"].map({
            "Graduate": 1,
            "Not Graduate": 0
        })

    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].map({
            "Male": 1,
            "Female": 0
        })

    df = df.reindex(columns=feature_columns, fill_value=0)
    # Scale and predict
    scaled_features = scaler.transform(df)

    # SCALLLING AD PREDICTINGG
  
    prediction = model.predict(scaled_features)[0]
    confidence = float(model.predict_proba(scaled_features)[0][1])

    return jsonify({
        "prediction": "Approved" if prediction == 1 else "Rejected",
        "confidence": round(confidence, 4)
    })

if __name__ == "__main__":
    app.run(debug=True) 