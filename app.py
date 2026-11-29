import joblib
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

# 1. Load the saved model, scaler, and sample test transactions
model = XGBClassifier()
model.load_model("fraud_xgb_model.json")
scaler = joblib.load("robust_scaler.pkl")
samples = pd.read_csv("sample_transactions.csv")

st.title("Credit Card Fraud Detection")
st.write("Test the trained XGBoost model (PR-AUC: 0.879) on unseen test transactions.")

# 2. Let the user pick a sample transaction from the test set
row_index = st.selectbox(
    "Select a Sample Test Transaction (Rows 0–4: Normal, Rows 5–9: Fraud):",
    samples.index
)

selected_row = samples.loc[[row_index]].copy()
actual_label = "Fraud" if selected_row["Class"].values[0] == 1 else "Normal"

st.write("**Transaction Preview (Unscaled):**")
st.dataframe(selected_row[["Time", "V1", "V2", "V14", "Amount"]])

# 3. Interactive probability cutoff slider (defaulting to our tuned 0.30 sweet spot)
threshold = st.slider("Decision Threshold (Probability Cutoff)", 0.10, 0.90, 0.30, 0.05)

# 4. Predict button
if st.button("Check Transaction"):
    features = selected_row.drop(columns=["Class"]).copy()
    features[["Time", "Amount"]] = scaler.transform(features[["Time", "Amount"]])

    fraud_prob = model.predict_proba(features)[0][1]
    prediction = "Fraud" if fraud_prob >= threshold else "Normal"

    if prediction == "Fraud":
        st.error(f"Prediction: {prediction} (Fraud Probability: {fraud_prob:.2%})")
    else:
        st.success(f"Prediction: {prediction} (Fraud Probability: {fraud_prob:.2%})")

    st.write(f"**Actual Label in Dataset:** {actual_label}")