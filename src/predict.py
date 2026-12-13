import os
import joblib
import pandas as pd

# Project path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "credit_model.pkl")

# Load trained model
model = joblib.load(MODEL_PATH)


def predict_credit_risk(input_data):

    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data])

    # Remove sensitive attributes
    input_df = input_df.drop(
        columns=["age", "gender"],
        errors="ignore"
    )

    # Prediction
    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    # Result
    result = {
        "prediction": int(prediction),
        "risk_level": (
            "High Risk" if prediction == 1 else "Low Risk"
        ),
        "risk_probability": round(float(probability), 4)
    }

    return result