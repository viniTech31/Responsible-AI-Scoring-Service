import streamlit as st
import pandas as pd
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_PATH = os.path.join(BASE_DIR, "data", "credit_data.csv")

st.set_page_config(
    page_title="Responsible AI Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Responsible AI Credit Scoring Dashboard")

st.write(
    "Monitor credit risk predictions, model explainability "
    "and fairness metrics."
)

# Load dataset
data = pd.read_csv(DATA_PATH)

# Dataset overview
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(data))
col2.metric("Total Features", len(data.columns) - 1)
col3.metric("High Risk Records", int(data["credit_risk"].sum()))

st.divider()

# Explainability
st.header("Model Explainability")

feature_image = os.path.join(
    OUTPUT_DIR,
    "feature_importance.png"
)

if os.path.exists(feature_image):
    st.image(
        feature_image,
        caption="SHAP Feature Importance",
        use_container_width=True
    )

st.divider()

# Fairness monitoring
st.header("Bias and Fairness Monitoring")

fairness_image = os.path.join(
    OUTPUT_DIR,
    "fairness_report.png"
)

if os.path.exists(fairness_image):
    st.image(
        fairness_image,
        caption="Accuracy Across Age and Gender Groups",
        use_container_width=True
    )

st.divider()

# Dataset preview
st.header("Credit Dataset")

st.dataframe(data.head(20), use_container_width=True)

st.success("Responsible AI Dashboard Loaded Successfully!")