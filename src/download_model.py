import mlflow

local_path = mlflow.artifacts.download_artifacts(
    artifact_uri="models:/Churn_XGB@champion",
    dst_path="models"
)

print(local_path)