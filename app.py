import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "credit_risk_sample.csv"
MODEL_PATH = BASE_DIR / "models" / "credit_risk_pipeline.pkl"
FEATURES = [
    "age", "monthly_income", "loan_amount", "loan_term_months",
    "credit_history", "employment_years", "existing_debt", "savings", "dependents"
]

st.set_page_config(page_title="Credit Risk Analysis", page_icon="📊", layout="wide")

def load_data():
    return pd.read_csv(DATA_PATH)

def ensure_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    from train_model import train_and_save
    return train_and_save()

@st.cache_resource
def get_model():
    return ensure_model()

def money(value):
    return f"₹{value:,.0f}"

def risk_label(probability):
    if probability < 0.25:
        return "Low Risk", "Approve for further verification"
    if probability < 0.55:
        return "Medium Risk", "Review Manually"
    return "High Risk", "Do Not Approve Automatically"

st.title("🏦 Credit Risk Analysis System")
st.caption("An educational machine-learning prototype for exploring loan default risk.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Overview Dashboard", "Applicant Risk Prediction", "Dataset Explorer", "Model Information"])
    st.divider()
    st.caption("Demo dataset contains synthetic records. Do not use this prototype for real lending decisions.")

data = load_data()
model = get_model()
data["risk_group"] = np.where(data["defaulted"] == 1, "Historical default", "No recorded default")

if page == "Overview Dashboard":
    st.subheader("Portfolio overview")
    total = len(data)
    defaults = int(data["defaulted"].sum())
    default_rate = defaults / total * 100 if total else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sample applications", f"{total:,}")
    c2.metric("Historical defaults", f"{defaults:,}")
    c3.metric("Default rate", f"{default_rate:.1f}%")
    c4.metric("Average loan amount", money(data["loan_amount"].mean()))
    left, right = st.columns(2)
    with left:
        fig = px.histogram(data, x="monthly_income", color="risk_group", nbins=30,
                           title="Monthly income distribution", labels={"monthly_income":"Monthly income (₹)"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        risk_counts = data["credit_history"].value_counts().rename_axis("Credit history").reset_index(name="Applicants")
        fig = px.bar(risk_counts, x="Credit history", y="Applicants", color="Credit history",
                     title="Applicants by credit history")
        st.plotly_chart(fig, use_container_width=True)
    fig = px.scatter(data.sample(min(500, len(data)), random_state=7), x="monthly_income",
                     y="loan_amount", color="risk_group", size="dependents",
                     title="Loan amount vs monthly income",
                     labels={"monthly_income":"Monthly income (₹)", "loan_amount":"Loan amount (₹)"})
    st.plotly_chart(fig, use_container_width=True)
    st.info("These charts describe the included synthetic teaching dataset, not real bank customers.")

elif page == "Applicant Risk Prediction":
    st.subheader("Evaluate a sample loan applicant")
    st.write("Enter applicant details to estimate the probability of default.")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            monthly_income = st.number_input("Monthly income (₹)", min_value=0, value=50000, step=1000)
            loan_amount = st.number_input("Loan amount (₹)", min_value=1000, value=300000, step=10000)
        with col2:
            loan_term_months = st.selectbox("Loan term", [12, 24, 36, 48, 60], index=2)
            credit_history = st.selectbox("Credit history", ["Good", "Average", "Poor"])
            employment_years = st.number_input("Employment years", min_value=0.0, max_value=60.0, value=4.0, step=0.5)
        with col3:
            existing_debt = st.number_input("Existing debt (₹)", min_value=0, value=30000, step=5000)
            savings = st.number_input("Savings (₹)", min_value=0, value=80000, step=5000)
            dependents = st.number_input("Number of dependents", min_value=0, max_value=15, value=1)
        submitted = st.form_submit_button("Analyze applicant", type="primary")
    if submitted:
        applicant = pd.DataFrame([{
            "age": age, "monthly_income": monthly_income, "loan_amount": loan_amount,
            "loan_term_months": loan_term_months, "credit_history": credit_history,
            "employment_years": employment_years, "existing_debt": existing_debt,
            "savings": savings, "dependents": dependents
        }])[FEATURES]
        default_probability = float(model.predict_proba(applicant)[0][1])
        label, recommendation = risk_label(default_probability)
        a, b, c = st.columns(3)
        a.metric("Estimated default risk", f"{default_probability*100:.1f}%")
        b.metric("Risk category", label)
        c.metric("Suggested next step", recommendation)
        st.progress(default_probability)
        if label == "Low Risk":
            st.success("Lower estimated risk in this demo model. Verify documents and eligibility before any real decision.")
        elif label == "Medium Risk":
            st.warning("The model indicates uncertainty. A human review is recommended.")
        else:
            st.error("The model estimates elevated default risk. Do not make an automated real-world decision from this result.")
        st.caption("The percentage is the model's estimated probability of default, not a guaranteed outcome or an actual loan approval probability.")

elif page == "Dataset Explorer":
    st.subheader("Explore the sample dataset")
    st.write("The included dataset is synthetic and was created for demonstrating the project workflow.")
    search_cols = st.multiselect("Choose columns to display", data.columns.tolist(), default=data.columns.tolist())
    st.dataframe(data[search_cols], use_container_width=True, height=420)
    st.download_button("Download dataset CSV", data=DATA_PATH.read_bytes(),
                       file_name="credit_risk_sample.csv", mime="text/csv")
    st.subheader("Summary statistics")
    st.dataframe(data[FEATURES + ["defaulted"]].describe(include="all").T, use_container_width=True)

else:
    st.subheader("Model information")
    st.markdown("""
    **Algorithm:** Random Forest Classifier  
    **Target column:** `defaulted` (1 = synthetic historical default, 0 = no recorded default)  
    **Input features:** age, income, loan amount, loan term, credit history, employment years, existing debt, savings and dependents.  
    **Preprocessing:** categorical encoding and numeric/categorical column handling in a scikit-learn pipeline.
    """)
    metrics_path = BASE_DIR / "models" / "model_metrics.txt"
    if metrics_path.exists():
        st.code(metrics_path.read_text(encoding="utf-8"))
    st.warning("This is a student demonstration only. It is trained on synthetic data, is not validated for lending, and must not be used to approve or reject real applicants.")
