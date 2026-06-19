from fastapi import FastAPI
from typing import List

from .schema import CustomerInput, PredictionResponse
from .service import predict

app = FastAPI(
    title="Customer Churn Prediction API",
)

@app.get("/")
def health():
    return {"health_status": "healthy"}

@app.post("/predict",response_model=PredictionResponse)
def predict_churn(customer: CustomerInput):
    return predict(customer)
