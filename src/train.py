import mlflow
import mlflow.sklearn
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    roc_auc_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from preprocessing import load_data, split_data, preprocessing

# 1. Data Loading & Type Casting
df = load_data("data/Telco-Customer-Churn.csv")

categorical_cols = df.select_dtypes(include=["object"]).columns
for col in categorical_cols:
    df[col] = df[col].astype("category")

X_train, X_test, y_train, y_test = split_data(df)

# 2. Preprocessor & Weights
preprocessor = preprocessing()
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# 3. Define Pipeline 1: Standard Preprocessing Models
standard_models = {
    "LogisticRegression": LogisticRegression(class_weight="balanced"),
    "SVM": SVC(
        kernel="rbf", class_weight="balanced", probability=True, random_state=42
    ),
    "RandomForest": RandomForestClassifier(random_state=42, class_weight="balanced"),
}

# 4. Define Pipeline 2: Native Categorical Models (Hardware accelerated)
native_models = {
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        enable_categorical=True,
        tree_method="hist",
    ),
    "CatBoost": CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        verbose=0,
        random_state=42,
        auto_class_weights="Balanced",
        cat_features=list(categorical_cols),  # Explicitly define categorical targets
    ),
}

# 5. Core Experiment Logic
mlflow.set_experiment("Customer_Churn_Prediction")


def evaluate_and_log(experiment_name, model_instance):
    with mlflow.start_run(run_name=experiment_name):
        # Train
        model_instance.fit(X_train, y_train)

        # Predict
        y_preds = model_instance.predict(X_test)
        y_prob = model_instance.predict_proba(X_test)[:, 1]

        # Evaluate
        accuracy = accuracy_score(y_test, y_preds)
        precision = precision_score(y_test, y_preds)
        recall = recall_score(y_test, y_preds)
        f1 = f1_score(y_test, y_preds)
        roc_auc = roc_auc_score(y_test, y_prob)

        # Log Metrics
        mlflow.log_metrics(
            {
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "roc_auc": float(roc_auc),
            }
        )

        # Log Model Payload
        mlflow.sklearn.log_model(
            sk_model=model_instance, name="model", serialization_format="pickle"
        )

        # Output Results
        print(f"{experiment_name}")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC-AUC  : {roc_auc:.4f}")
        print("-" * 40)


# 6. Execute Standard Models (Requires Scikit-Learn Pipeline)
for name, classifier in standard_models.items():
    pipeline = Pipeline([("preprocessing", preprocessor), ("classifier", classifier)])
    evaluate_and_log(name, pipeline)

# 7. Execute Native Models (Raw Data Passthrough)
for name, model in native_models.items():
    evaluate_and_log(name, model)
