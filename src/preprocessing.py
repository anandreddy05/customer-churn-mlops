import os
import pandas as pd
import joblib

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


def load_data(filepath: str):
    df = pd.read_csv(filepath)
    df.drop(columns=["customerID"], inplace=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df


numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]

categorical_features = [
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
    "SeniorCitizen",
]


def preprocessing():
    numerical_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(
        steps=[("ohe", OneHotEncoder(handle_unknown="ignore"))]
    )
    transformer = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return transformer


def split_data(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


# def save_preprocessor(preprocessor):

#     os.makedirs("artifacts", exist_ok=True)

#     joblib.dump(preprocessor, "artifacts/preprocessor.pkl")


# if __name__ == "__main__":
#     df = load_data("data/Telco-Customer-Churn.csv")

#     X_train, X_test, y_train, y_test = split_data(df)

#     preprocessor = preprocessing()

#     preprocessor.fit(X_train)

#     save_preprocessor(preprocessor)

#     print("Preprocessor saved successfully!")
