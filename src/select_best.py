"""Query MLflow runs, pick the best model by RMSE, register it and give it the 'champion' alias."""
import json
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "house-price-prediction")
MODEL_NAME = os.getenv("MODEL_NAME", "house-price-model")
PRIMARY_METRIC = "rmse"  # lower is better


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"Experiment '{EXPERIMENT_NAME}' not found - run training first")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{PRIMARY_METRIC} ASC"],
    )
    if not runs:
        raise RuntimeError("No finished runs found")

    print(f"{'run_name':<28}{'rmse':>8}{'mae':>8}{'r2':>8}")
    for r in runs:
        m = r.data.metrics
        print(f"{r.info.run_name:<28}{m['rmse']:>8.4f}{m['mae']:>8.4f}{m['r2']:>8.4f}")

    best = runs[0]
    print(f"\nBest run: {best.info.run_name} ({best.info.run_id}) rmse={best.data.metrics['rmse']:.4f}")

    # Register the best model's artifact and point the 'champion' alias at it
    mv = mlflow.register_model(f"runs:/{best.info.run_id}/model", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    client.set_tag(best.info.run_id, "best_model", "true")
    print(f"Registered {MODEL_NAME} v{mv.version} with alias 'champion'")

    info = {
        "run_id": best.info.run_id,
        "run_name": best.info.run_name,
        "model_name": MODEL_NAME,
        "model_version": mv.version,
        "model_uri": f"models:/{MODEL_NAME}@champion",
        "params": best.data.params,
        "metrics": best.data.metrics,
    }
    (ROOT / "best_model_info.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
