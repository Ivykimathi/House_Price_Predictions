# House Price Prediction — Airflow + MLflow + FastAPI

End-to-end ML pipeline: **Apache Airflow** orchestrates hyperparameter tuning, **MLflow** tracks every run and registers the best model, and **FastAPI** serves the best model through a `/predict` endpoint.

## Dataset
[California Housing](https://www.kaggle.com/datasets/camnugent/california-housing-prices) (from the StatLib repository, 1990 US Census), 20,640 block groups and 8 numeric features. The target `MedHouseVal` is the median house value in units of **$100,000**. Stored in `data/california_housing.csv`.

| Feature | Meaning |
|---|---|
| MedInc | Median income (tens of thousands USD) |
| HouseAge | Median house age (years) |
| AveRooms / AveBedrms | Average rooms / bedrooms per household |
| Population | Block group population |
| AveOccup | Average household size |
| Latitude / Longitude | Location |

## Project structure
```
dags/house_price_pipeline.py   Airflow DAG: check_data + check_mlflow_server -> train_models -> select_best_model
src/train.py                   Hyperparameter grid search, one MLflow run per combination
src/select_best.py             Queries MLflow runs, picks lowest RMSE, registers it as house-price-model@champion
app/main.py                    FastAPI app serving the champion model (POST /predict)
requirements.txt               ML / serving dependencies
requirements-airflow.txt       Airflow dependency (installed separately, see below)
colab/house_price_mlops_colab.ipynb   Self-contained Google Colab version of the whole pipeline
tools/build_notebook.py        Regenerates the Colab notebook from the source files
env.sh, start_*.sh             Helper scripts to run each service
```

## Hyperparameter search space
`GradientBoostingRegressor` with 2 × 2 × 2 = **8 combinations**:

| Parameter | Values |
|---|---|
| n_estimators | 100, 300 |
| max_depth | 3, 5 |
| learning_rate | 0.05, 0.1 |

Each run logs its hyperparameters, metrics (**RMSE**, MAE, R² on a 20% hold-out test set) and the trained model artifact. The primary metric is **RMSE** (lower is better).

## Results
| Run | RMSE | MAE | R² |
|---|---|---|---|
| **gbr_n300_d5_lr0.1 (best)** | **0.4652** | **0.3070** | **0.8349** |
| gbr_n300_d5_lr0.05 | 0.4790 | 0.3197 | 0.8249 |
| gbr_n100_d5_lr0.1 | 0.4971 | 0.3348 | 0.8115 |
| gbr_n300_d3_lr0.1 | 0.4989 | 0.3364 | 0.8101 |
| gbr_n100_d5_lr0.05 | 0.5198 | 0.3531 | 0.7938 |
| gbr_n300_d3_lr0.05 | 0.5216 | 0.3551 | 0.7924 |
| gbr_n100_d3_lr0.1 | 0.5422 | 0.3716 | 0.7756 |
| gbr_n100_d3_lr0.05 | 0.5805 | 0.4054 | 0.7428 |

The best run is registered in the MLflow Model Registry as **`house-price-model`** with the alias **`champion`**.

## Run in Google Colab
Upload `colab/house_price_mlops_colab.ipynb` to [Colab](https://colab.research.google.com) (File → Upload notebook) and choose **Runtime → Run all**. It installs everything (about 3–5 minutes), runs the Airflow DAG, serves the model with FastAPI and sends a prediction. It also prints links that open the MLflow, Airflow and Swagger UIs in your browser.

The notebook is generated from the source files with `python tools/build_notebook.py`. Re-run that after you change the code.

## Setup (Linux / macOS, Python 3.12)
Airflow pins many dependencies that conflict with MLflow, so the project uses two virtual environments. The DAG runs the training scripts with `.venv/bin/python`.

```bash
# ML environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Airflow environment
python3.12 -m venv airflow-venv
airflow-venv/bin/pip install -r requirements-airflow.txt \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt
```

## Run
Use three terminals:

```bash
./start_mlflow.sh     # MLflow UI      -> http://127.0.0.1:5000
./start_airflow.sh    # Airflow UI     -> http://127.0.0.1:8080  (login: admin / admin)
```

In the Airflow UI, unpause and trigger **`house_price_training_pipeline`**, or from the command line:
```bash
source env.sh && airflow dags unpause house_price_training_pipeline && airflow dags trigger house_price_training_pipeline
```

Once the DAG succeeds, start the API:
```bash
./start_api.sh        # FastAPI        -> http://127.0.0.1:8000/docs
```

## API
**Endpoint:** `POST http://127.0.0.1:8000/predict`

Example request (a new datapoint that is not in the dataset):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "MedInc": 6.25, "HouseAge": 18.0, "AveRooms": 6.1, "AveBedrms": 1.05,
  "Population": 1450.0, "AveOccup": 2.8, "Latitude": 37.55, "Longitude": -121.95
}'
```
Response:
```json
{
  "predicted_median_house_value": 3.1033,
  "predicted_price_usd": 310332.37,
  "model_name": "house-price-model",
  "model_version": "1",
  "run_id": "8e8c2ca400ca4ff6a51b3cf1550046b1"
}
```
Other endpoints: `GET /health`, and `GET /docs` for the Swagger UI.
