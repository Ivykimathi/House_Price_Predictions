"""Train house-price models over a hyperparameter search space and log each run to MLflow."""
import itertools
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "california_housing.csv"
TARGET = "MedHouseVal"

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "house-price-prediction")

# Hyperparameter search space: 2 x 2 x 2 = 8 distinct combinations
SEARCH_SPACE = {
    "n_estimators": [100, 300],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
}


def load_data():
    df = pd.read_csv(DATA_PATH)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    X_train, X_test, y_train, y_test = load_data()

    keys = list(SEARCH_SPACE)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*SEARCH_SPACE.values())]
    print(f"Running {len(combos)} hyperparameter combinations")

    for i, params in enumerate(combos, 1):
        run_name = f"gbr_n{params['n_estimators']}_d{params['max_depth']}_lr{params['learning_rate']}"
        with mlflow.start_run(run_name=run_name):
            model = GradientBoostingRegressor(random_state=42, **params)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            metrics = {
                "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
                "mae": float(mean_absolute_error(y_test, preds)),
                "r2": float(r2_score(y_test, preds)),
            }
            mlflow.log_params({**params, "model_type": "GradientBoostingRegressor"})
            mlflow.log_metrics(metrics)
            mlflow.set_tag("dataset", "California Housing (StatLib / Kaggle)")
            mlflow.sklearn.log_model(
                model,
                name="model",
                signature=infer_signature(X_train, preds),
                input_example=X_train.head(3),
                # MLflow 3 serializes sklearn models with skops; trust the tree type used by GBR
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
            print(f"[{i}/{len(combos)}] {run_name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
