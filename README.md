# Responsible AI Scoring Service

## Project Overview

The **Responsible AI Scoring Service** is a machine learning-based credit scoring application that predicts the credit risk of loan applicants. It integrates explainable AI, fairness monitoring, model monitoring, audit logging, and REST API deployment.

The project demonstrates how machine learning models can be deployed with responsible AI practices to improve transparency and monitoring.

## Objectives

- Build a machine learning model for credit risk prediction.
- Deploy the model using a Flask REST API.
- Integrate explainable AI using SHAP.
- Monitor fairness across gender and age groups.
- Track model performance and data quality.
- Maintain audit logs for monitoring.
- Containerize the application using Docker.
- Visualize results through a Streamlit dashboard.

## Technologies Used

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- SHAP
- Matplotlib
- Streamlit
- Docker
- REST API

## Project Structure

```text
Responsible-AI-Scoring-Service/
│
├── data/
│   └── credit_data.csv
│
├── logs/
│   └── audit.log
│
├── models/
│   └── credit_model.pkl
│
├── outputs/
│   ├── feature_importance.png
│   └── fairness_report.png
│
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── explainability.py
│   ├── fairness.py
│   └── monitoring.py
│
├── app.py
├── dashboard.py
├── test_api.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Features

### 1. Credit Risk Prediction
Uses a Random Forest classification model to predict the credit risk of loan applicants.

### 2. Explainable AI
Uses SHAP (SHapley Additive exPlanations) to understand the influence of input features on model predictions.

### 3. Fairness Monitoring
Evaluates model performance across different gender and age groups and generates a fairness report.

### 4. Model Monitoring
Monitors data quality, model performance, and prediction-rate differences between datasets.

### 5. Audit Logging
Maintains logs of model-related activities and monitoring information.

### 6. REST API
Uses Flask to expose the trained model through a prediction endpoint.

### 7. Interactive Dashboard
Uses Streamlit to display dataset information, feature importance, fairness reports, and data previews.

### 8. Docker Deployment
Packages the application and its dependencies into a Docker container.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Responsible-AI-Scoring-Service.git
cd Responsible-AI-Scoring-Service
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Model Training

Run the following command to train the credit scoring model:

```bash
python src/train.py
```

The trained model is saved in the `models/` directory.

## Run the Flask API

Start the Flask application:

```bash
python app.py
```

The API runs locally at:

```text
http://127.0.0.1:5000
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks API availability |
| POST | `/predict` | Predicts credit risk |

## Test the API

With the Flask application running, open another terminal and execute:

```bash
python test_api.py
```

The test script sends a sample applicant record to the prediction endpoint and displays the API response.

## Run the Streamlit Dashboard

Execute:

```bash
python -m streamlit run dashboard.py
```

Open the dashboard at:

```text
http://localhost:8501
```

The dashboard displays dataset information, SHAP feature importance, fairness analysis, and data previews.

## Docker Deployment

### 1. Build the Docker Image

```bash
docker build -t responsible-ai-scoring .
```

### 2. Run the Docker Container

```bash
docker run -d -p 5000:5000 --name responsible-ai-container responsible-ai-scoring
```

### 3. Access the Application

```text
http://localhost:5000
```

### 4. Check Running Containers

```bash
docker ps
```

## Outputs

The project generates the following outputs:

- **Feature Importance:** SHAP-based feature importance visualization.
- **Fairness Report:** Comparison of model performance across demographic groups.
- **Audit Log:** Records monitoring and model-related activities.
- **Trained Model:** Saved machine learning model used for predictions.

## Dataset

The project uses a synthetic credit dataset containing applicant information such as age, gender, annual income, employment years, loan amount, credit history, debt-to-income ratio, and loan purpose.

The target variable is `credit_risk`:

- `0` – Lower Risk
- `1` – Higher Risk

The dataset is intended for educational and demonstration purposes.

## Limitations

- The model's predictive performance is limited and requires further improvement.
- Fairness monitoring uses basic group-level comparisons and does not establish that the model is free from bias.
- Prediction-rate differences are basic monitoring signals, not proof of actual data or concept drift.
- The application is an educational demonstration and is not intended for real-world lending decisions.

## Conclusion

The Responsible AI Scoring Service demonstrates an end-to-end machine learning deployment workflow with credit risk prediction, explainability, fairness monitoring, audit logging, model monitoring, REST API integration, an interactive dashboard, and Docker containerization.

The project highlights the importance of transparency, accountability, and responsible practices when deploying machine learning systems.
