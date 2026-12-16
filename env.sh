# Source this file: `source env.sh`
export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AIRFLOW_HOME="$PROJECT_DIR/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PROJECT_DIR/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PATH="$PROJECT_DIR/airflow-venv/bin:$PATH"
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export MLFLOW_DISABLE_AGENT_HINT=1
