import os
import sys
import logging

from flask import Flask, request, jsonify

# Import prediction module
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from predict import predict_credit_risk

app = Flask(__name__)

# Audit logging
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "logs", "audit.log")

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Responsible AI Credit Scoring API",
        "status": "Running"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        result = predict_credit_risk(data)

        logging.info(
            "API Prediction: %s",
            result
        )

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )