import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "credit_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "credit_model.pkl")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data and model
data = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Separate features and target
X = data.drop(columns=["credit_risk", "age", "gender"])
y = data["credit_risk"]

# Split data
X_train, X_test, y_train, y_test, sensitive_train, sensitive_test = train_test_split(
    X,
    y,
    data[["age", "gender"]],
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Predictions
predictions = model.predict(X_test)

# Add predictions and actual values
results = sensitive_test.copy()
results["actual"] = y_test.values
results["predicted"] = predictions

# Create age groups
results["age_group"] = pd.cut(
    results["age"],
    bins=[20, 30, 40, 50, 60, 70],
    labels=["21-30", "31-40", "41-50", "51-60", "61-70"]
)

# Gender fairness
gender_results = results.groupby(
    "gender", observed=False
).apply(
    lambda group: accuracy_score(
        group["actual"], group["predicted"]
    ),
    include_groups=False
)

# Age fairness
age_results = results.groupby(
    "age_group", observed=False
).apply(
    lambda group: accuracy_score(
        group["actual"], group["predicted"]
    )
)

print("\nGENDER FAIRNESS REPORT")
print(gender_results)

print("\nAGE GROUP FAIRNESS REPORT")
print(age_results)

# Plot fairness dashboard
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

gender_results.plot(
    kind="bar",
    ax=axes[0],
    title="Accuracy by Gender"
)

age_results.plot(
    kind="bar",
    ax=axes[1],
    title="Accuracy by Age Group"
)

axes[0].set_ylabel("Accuracy")
axes[1].set_ylabel("Accuracy")

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "fairness_report.png"
)

plt.savefig(output_path)
plt.close()

print("\nFairness analysis completed!")
print("Report saved:", output_path)