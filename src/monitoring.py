import os
import json
import joblib
import pandas as pd
import logging

from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "credit_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "credit_model.pkl")
LOG_PATH = os.path.join(BASE_DIR, "logs", "audit.log")

# Configure logging
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Load dataset and model
data = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Data quality monitoring
print("\nDATA QUALITY REPORT")

missing_values = data.isnull().sum().sum()
duplicate_values = data.duplicated().sum()

print("Missing values:", missing_values)
print("Duplicate records:", duplicate_values)
print("Total records:", len(data))

# Prepare data
X = data.drop(columns=["credit_risk", "age", "gender"])
y = data["credit_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Generate predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Model performance
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("Accuracy:", round(accuracy, 4))

# Prediction drift monitoring
print("\nPREDICTION DRIFT REPORT")

train_predictions = model.predict(X_train)

train_mean = train_predictions.mean()
test_mean = predictions.mean()

drift = abs(train_mean - test_mean)

print("Training prediction rate:", round(train_mean, 4))
print("Testing prediction rate:", round(test_mean, 4))
print("Prediction drift:", round(drift, 4))

# Log every prediction
for i in range(len(predictions)):

    record = {
        "prediction": int(predictions[i]),
        "risk_probability": round(float(probabilities[i]), 4)
    }

    logging.info(json.dumps(record))

# Log monitoring metrics
logging.info(
    f"DATA QUALITY: Missing={missing_values}, "
    f"Duplicates={duplicate_values}"
)

logging.info(
    f"MODEL PERFORMANCE: Accuracy={accuracy:.4f}"
)

logging.info(
    f"PREDICTION DRIFT: {drift:.4f}"
)

print("\nMonitoring completed successfully!")
print("Audit logs saved:", LOG_PATH)