from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Credit Card Fraud Detection")


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "models" / "fraud_detection_model.pkl")


@st.cache_data
def load_samples():
    return pd.read_csv(BASE_DIR / "data" / "sample_transactions.csv")


model = load_model()
samples = load_samples()

# Only the 30 training columns. Class is never given to the model.
features = samples[model.feature_names_in_]

st.title("Credit Card Fraud Detection")
st.write(
    "This app uses a trained Random Forest model to check whether a credit card "
    "transaction looks legitimate or fraudulent. The sample transactions come "
    "from the European Credit Card Fraud Detection dataset."
)

selected = st.selectbox(
    "Select a sample transaction",
    options=range(len(samples)),
    format_func=lambda i: f"Transaction {i + 1} (Amount: {samples.loc[i, 'Amount']:.2f})",
)

if st.button("Check Transaction"):
    transaction = features.iloc[[selected]]
    probability = model.predict_proba(transaction)[0, 1]

    if probability >= 0.5:
        st.error("Fraudulent Transaction")
    else:
        st.success("Legitimate Transaction")

    st.metric("Fraud Probability", f"{probability:.2%}")

    st.subheader("Transaction Details")
details = pd.DataFrame({
    "Feature": features.columns,
    "Value": features.iloc[selected].to_numpy(),
})
st.dataframe(details, hide_index=True)

st.caption(
    "Disclaimer: This app is for educational purposes only. "
    "Do not use it for real banking or financial decisions."
)