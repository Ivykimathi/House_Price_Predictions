"""Airflow DAG: validate data -> train models over a hyperparameter grid (MLflow) -> select & register best model."""
import os
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = Path(__file__).resolve().parents[1]
# ML code runs in its own venv so MLflow/scikit-learn don't conflict with Airflow's pinned deps.
# Override with ML_PYTHON (e.g. in Google Colab, where the ML stack is in the main Python).
PYTHON = os.getenv("ML_PYTHON", str(PROJECT_DIR / ".venv" / "bin" / "python"))
ENV = {
    "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    "MLFLOW_EXPERIMENT": "house-price-prediction",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
}

with DAG(
    dag_id="house_price_training_pipeline",
    description="Hyperparameter tuning with MLflow and best-model selection",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlflow", "house-price"],
) as dag:
    check_data = BashOperator(
        task_id="check_data",
        bash_command=(
            f"{PYTHON} -c \"import pandas as pd; df = pd.read_csv('{PROJECT_DIR}/data/california_housing.csv'); "
            "assert len(df) > 0 and df.isna().sum().sum() == 0; print('rows:', len(df))\""
        ),
        env=ENV,
        append_env=True,
    )

    check_mlflow = BashOperator(
        task_id="check_mlflow_server",
        bash_command="curl -sf http://127.0.0.1:5000/health && echo ' MLflow is up'",
    )

    train_models = BashOperator(
        task_id="train_models",
        bash_command=f"cd {PROJECT_DIR} && {PYTHON} src/train.py",
        env=ENV,
        append_env=True,
    )

    select_best_model = BashOperator(
        task_id="select_best_model",
        bash_command=f"cd {PROJECT_DIR} && {PYTHON} src/select_best.py",
        env=ENV,
        append_env=True,
    )

    [check_data, check_mlflow] >> train_models >> select_best_model
