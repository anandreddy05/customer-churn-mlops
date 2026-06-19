import json
import os
import optuna
import mlflow
import mlflow.xgboost
import warnings

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    roc_auc_score,
    f1_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold


from xgboost import XGBClassifier

from preprocessing import load_data, split_data

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load & Prepare Data
df = load_data("data/Telco-Customer-Churn.csv")

categorical_cols = df.select_dtypes(include=["object"]).columns
for col in categorical_cols:
    df[col] = df[col].astype("category")

X_train, X_test, y_train, y_test = split_data(df)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()


def log_best_model(run_name, model_instance):
    with mlflow.start_run(run_name=run_name):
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

        # Log parameters and metrics
        mlflow.log_params(model_instance.get_params())
        mlflow.log_metrics(
            {
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "roc_auc": float(roc_auc),
            }
        )

        # Log model with explicit pip requirements for uv environment
        mlflow.xgboost.log_model(xgb_model=model_instance, name="model")

        print(f"\n[Logged Final Model: {run_name}]")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC-AUC  : {roc_auc:.4f}")
        print("-" * 40)


# 3. XGBoost Objective Function
def objective_xgb(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 5),
        "gamma": trial.suggest_float("gamma", 0, 0.5),
        # Static parameters
        "scale_pos_weight": scale_pos_weight,
        "enable_categorical": True,
        "tree_method": "hist",
        "device": "cuda",
        "eval_metric": "logloss",
        "random_state": 42,
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
    }

    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")

    return scores.mean()


# 4. Execution Pipeline
if __name__ == "__main__":
    # Create the new experiment
    mlflow.set_experiment("Customer_Churn_Hyperparameter_Tuning")

    print("Starting Optuna Study: XGBoost...")
    # Suppress Optuna's per-trial print statements for a cleaner console
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Run the study
    # study_xgb = optuna.create_study(direction="maximize")
    study_xgb = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(),
    )
    study_xgb.optimize(
        objective_xgb, n_trials=50
    )  # Increased to 50 since we dropped CatBoost

    print(f"\nStudy Complete! Best ROC-AUC Found: {study_xgb.best_value:.4f}")
    print("Best Parameters:")
    for key, value in study_xgb.best_params.items():
        print(f"  {key}: {value}")

    # Extract best params, inject static params, and log final model
    best_xgb_params = study_xgb.best_params
    
    

    os.makedirs("artifacts", exist_ok=True)

    with open(
        "artifacts/best_params.json",
        "w"
    ) as f:
        json.dump(best_xgb_params, f, indent=4)

    best_xgb_params.update(
        {
            "scale_pos_weight": scale_pos_weight,
            "enable_categorical": True,
            "tree_method": "hist",
            "device": "cuda",
            "eval_metric": "logloss",
            "random_state": 42,
        }
    )

    log_best_model("Tuned_XGBoost_Production", XGBClassifier(**best_xgb_params))
