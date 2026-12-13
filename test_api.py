import requests

url = "http://127.0.0.1:5000/predict"

customer = {
    "age": 30,
    "gender": "Female",
    "annual_income": 500000,
    "employment_years": 5,
    "loan_amount": 250000,
    "loan_duration_months": 24,
    "credit_history": "Good",
    "debt_to_income": 0.35,
    "existing_loans": 1,
    "housing": "Owned",
    "loan_purpose": "Personal"
}

response = requests.post(url, json=customer)

print("API STATUS:", response.status_code)
print("\nPREDICTION RESULT:")
print(response.json())