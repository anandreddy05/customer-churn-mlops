from xgboost import XGBClassifier
from .schema import CustomerInput

import pandas as pd

model = XGBClassifier()
model.load_model("models/model.ubj")

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def predict(customer: CustomerInput):

    df = pd.DataFrame([customer.model_dump()])

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    prediction = "Churn" if pred == 1 else "Not Churn"
    confidence = "High" if prob > 0.8 else "Medium" if prob > 0.6 else "Low"

    return {
        "prediction": prediction,
        "churn_probability": round(float(prob), 4),
        "confidence": confidence,
    }
