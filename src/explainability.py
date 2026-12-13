import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "credit_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "credit_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model and dataset
model = joblib.load(MODEL_PATH)
data = pd.read_csv(DATA_PATH)

# Prepare features
X = data.drop(columns=["credit_risk", "age", "gender"])

# Transform data
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(X)

feature_names = preprocessor.get_feature_names_out()

# SHAP explainer
explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_transformed[:100])

# Handle SHAP output formats
if isinstance(shap_values, list):
    values = shap_values[1]
elif shap_values.ndim == 3:
    values = shap_values[:, :, 1]
else:
    values = shap_values

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": abs(values).mean(axis=0)
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP IMPORTANT FEATURES")
print(importance.head(10).to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"].head(10)[::-1],
    importance["Importance"].head(10)[::-1]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.title("Credit Scoring - SHAP Feature Importance")

plt.tight_layout()

# Save graph
output_path = os.path.join(
    OUTPUT_DIR,
    "feature_importance.png"
)

plt.savefig(output_path)
plt.close()

print("\nSHAP explanation completed!")
print("Graph saved:", output_path)