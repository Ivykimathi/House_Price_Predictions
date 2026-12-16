"""Build colab/house_price_mlops_colab.ipynb from the repo's source files (single source of truth)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


def writefile(rel):
    code(f"%%writefile {{PROJECT}}/{rel}\n" + (ROOT / rel).read_text())


md("""
# House Price Prediction — Airflow + MLflow + FastAPI (Google Colab)

This notebook runs the full pipeline inside Colab:

1. **Apache Airflow** runs a DAG that checks the data, trains models and selects the best one.
2. **MLflow** logs 8 hyperparameter runs (GradientBoostingRegressor) and registers the best model as `house-price-model@champion`.
3. **FastAPI** serves the champion model on `POST /predict`, and we send it a new, unseen datapoint.

**How to use:** `Runtime → Run all`. The first cell takes about 3–5 minutes (it installs Airflow).
Links to the **MLflow UI**, **Airflow UI** and **FastAPI Swagger UI** are printed further down. Open them for your screenshots.

Dataset: California Housing (StatLib / [Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices)), 20,640 rows.
The target `MedHouseVal` is the median house value in units of $100,000.
""")

md("## 1. Install dependencies\nThe ML stack goes into Colab's Python. Airflow goes into its own virtual environment (Python 3.12) because its pinned dependencies clash with MLflow, the same layout as the repo.")
code("""
!pip install -q mlflow==3.18.1 fastapi uvicorn
!pip install -q uv
!uv venv -q -p 3.12 /content/airflow-venv
!uv pip install -q -p /content/airflow-venv/bin/python "apache-airflow==2.10.5" \\
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt"
!/content/airflow-venv/bin/airflow version
""")

md("## 2. Project layout and environment")
code("""
import os, sys, time, json, subprocess
from pathlib import Path

BASE = Path("/content") if Path("/content").exists() else Path.cwd()
PROJECT = BASE / "house-price-mlops"
for d in ["dags", "src", "app", "data"]:
    (PROJECT / d).mkdir(parents=True, exist_ok=True)

os.environ.update({
    "AIRFLOW_HOME": str(PROJECT / "airflow_home"),
    "AIRFLOW__CORE__DAGS_FOLDER": str(PROJECT / "dags"),
    "AIRFLOW__CORE__LOAD_EXAMPLES": "False",
    "AIRFLOW__WEBSERVER__ENABLE_PROXY_FIX": "True",
    "ML_PYTHON": sys.executable,            # DAG tasks run the ML scripts with Colab's Python
    "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
    "PATH": f"{BASE}/airflow-venv/bin:" + os.environ["PATH"],
})
os.chdir(PROJECT)


def public_url(port):
    \"\"\"In Colab, return a browser URL for a server running inside the notebook.\"\"\"
    try:
        from google.colab.output import eval_js
        return eval_js(f"google.colab.kernel.proxyPort({port})")
    except ImportError:
        return f"http://127.0.0.1:{port}/"


def start_background(name, cmd):
    log = open(PROJECT / f"logs_{name}.txt", "w")
    return subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_for(url, timeout=120):
    import urllib.request
    for _ in range(timeout):
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"{url} did not come up")

print("Project dir:", PROJECT)
""")

md("## 3. Dataset\nDownload California Housing and save it as a CSV, as in the repo's `data/` folder.")
code("""
from sklearn.datasets import fetch_california_housing
df = fetch_california_housing(as_frame=True).frame
df.to_csv(PROJECT / "data" / "california_housing.csv", index=False)
print(df.shape)
df.head()
""")

md("""
## 4. Project code
These cells write the same files as the GitHub repo.

* `src/train.py`: loops over a **hyperparameter grid** (n_estimators × max_depth × learning_rate = 8 combinations). Each combination becomes one **MLflow run** that logs its hyperparameters, metrics (RMSE, MAE, R² on a 20% test split) and the trained model.
* `src/select_best.py`: **queries MLflow** for all finished runs sorted by RMSE, registers the best one in the **Model Registry** and gives it the alias `champion`.
* `dags/house_price_pipeline.py`: the **Airflow DAG**: `check_data` + `check_mlflow_server` → `train_models` → `select_best_model`.
* `app/main.py`: the **FastAPI** app. It loads `models:/house-price-model@champion` at startup and exposes `POST /predict`.
""")
for rel in ["src/train.py", "src/select_best.py", "dags/house_price_pipeline.py", "app/main.py"]:
    writefile(rel)

md("## 5. Start the MLflow tracking server\nThe server stores runs in a SQLite database and model files in `mlartifacts/`.")
code("""
mlflow_proc = start_background(
    "mlflow",
    f"{sys.executable} -m mlflow server --backend-store-uri sqlite:///mlflow.db "
    "--artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000 --allowed-hosts '*'",
)
wait_for("http://127.0.0.1:5000/health")
print("MLflow UI:", public_url(5000))
""")

md("## 6. Run the Airflow DAG\n`airflow dags test` runs every task of the DAG in order and records the DAG run in Airflow's database.")
code("""
!airflow db migrate > /dev/null
!airflow users create -u admin -p admin -f Admin -l User -r Admin -e admin@example.com > /dev/null 2>&1 || true
!airflow dags reserialize > /dev/null 2>&1   # register the DAG in Airflow's DB so it shows in the UI
!airflow dags unpause house_price_training_pipeline > /dev/null 2>&1
!airflow dags list 2>/dev/null | grep house_price
# Run the whole DAG; the filter keeps the task results and training/selection output (full log: logs_dag_test.txt)
!airflow dags test house_price_training_pipeline > logs_dag_test.txt 2>&1; \\
  sed 's/\\x1b\\[[0-9;]*m//g' logs_dag_test.txt | sed -E 's/^\\[[^]]*\\] \\{subprocess\\.py:[0-9]+\\} INFO - //' \\
  | grep -E "^\\[[0-9]/8\\]|^run_name|^gbr_|^Best run|^Registered|Marking task as SUCCESS|DagRun Finished" \\
  | sed -E 's/.*Marking task as SUCCESS.*(task_id=[^,]*).*/  SUCCESS \\1/; s/.*DagRun Finished.*(state=[a-z_]+).*/DAG run finished: \\1/' \\
  | awk '!seen[$0]++'
""")
code("""
# Task states of the DAG run (all should be 'success')
!airflow tasks states-for-dag-run house_price_training_pipeline \\
    $(airflow dags list-runs -d house_price_training_pipeline -o plain 2>/dev/null | awk 'NR==2{print $2}') -o plain 2>/dev/null
""")

md("**Optional — Airflow UI** for a screenshot of the successful DAG run (login `admin` / `admin`):")
code("""
airflow_proc = start_background("airflow_web", "airflow webserver --port 8080")
wait_for("http://127.0.0.1:8080/health", timeout=180)
print("Airflow UI:", public_url(8080))
""")

md("## 7. Best model selection\nQuery the MLflow runs from code. The top row (lowest RMSE) is the model registered as `champion`.")
code("""
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
runs = mlflow.search_runs(experiment_names=["house-price-prediction"], order_by=["metrics.rmse ASC"])
cols = ["tags.mlflow.runName", "params.n_estimators", "params.max_depth", "params.learning_rate",
        "metrics.rmse", "metrics.mae", "metrics.r2"]
display(runs[cols])

mv = mlflow.MlflowClient().get_model_version_by_alias("house-price-model", "champion")
print(f"Champion: house-price-model v{mv.version} from run {mv.run_id}")
print("Open the MLflow UI for screenshots:", public_url(5000))
""")

md("## 8. Serve the best model with FastAPI")
code("""
api_proc = start_background("api", f"{sys.executable} -m uvicorn app.main:app --host 127.0.0.1 --port 8000")
wait_for("http://127.0.0.1:8000/health")
print("Swagger UI:", public_url(8000) + "docs")
""")

md("""
## 9. Inference on a new, unseen datapoint
The datapoint below is made up. The next cell checks that it does not appear in the dataset.
For the Swagger screenshot: open the Swagger UI link above, then **POST /predict → Try it out → Execute** (the same datapoint is pre-filled).
""")
code("""
import requests
import pandas as pd

new_house = {
    "MedInc": 6.25, "HouseAge": 18.0, "AveRooms": 6.1, "AveBedrms": 1.05,
    "Population": 1450.0, "AveOccup": 2.8, "Latitude": 37.55, "Longitude": -121.95,
}
in_dataset = (df[list(new_house)] == pd.Series(new_house)).all(axis=1).any()
print("Datapoint present in dataset:", in_dataset)

resp = requests.post("http://127.0.0.1:8000/predict", json=new_house)
print("POST /predict ->", resp.status_code)
print(json.dumps(resp.json(), indent=2))
""")

nb.cells = cells
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
               "colab": {"provenance": []}}
out = ROOT / "colab" / "house_price_mlops_colab.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
