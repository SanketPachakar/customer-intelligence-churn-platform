"""
MLflow experiment tracking wrapper around churn_model.train_and_compare().
Run: python src/models/track_experiment.py
Then: mlflow ui   (open http://localhost:5000)

Requires: pip install mlflow (not installed in this offline sandbox, so this
file is provided as ready-to-run once you have it locally).
"""
import mlflow
import mlflow.sklearn
from src.models.churn_model import train_and_compare

def run_with_tracking():
    mlflow.set_experiment("customer_churn_prediction")
    df, best_model, results_df = train_and_compare()

    with mlflow.start_run(run_name=results_df.iloc[0]["model"]):
        best_row = results_df.iloc[0]
        mlflow.log_param("model_type", best_row["model"])
        mlflow.log_metric("roc_auc", best_row["roc_auc"])
        mlflow.log_metric("pr_auc", best_row["pr_auc"])
        mlflow.log_metric("f1", best_row["f1"])
        mlflow.log_metric("precision", best_row["precision"])
        mlflow.log_metric("recall", best_row["recall"])
        mlflow.sklearn.log_model(best_model, "model")
        print(f"Logged run for {best_row['model']} to MLflow.")

    # Log all other models compared as separate runs too
    for _, row in results_df.iloc[1:].iterrows():
        with mlflow.start_run(run_name=row["model"]):
            mlflow.log_param("model_type", row["model"])
            mlflow.log_metric("roc_auc", row["roc_auc"])
            mlflow.log_metric("pr_auc", row["pr_auc"])
            mlflow.log_metric("f1", row["f1"])

if __name__ == "__main__":
    run_with_tracking()
