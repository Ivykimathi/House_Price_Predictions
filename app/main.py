"""FastAPI service that serves the best (champion) house-price model from the MLflow Model Registry."""
import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_URI = os.getenv("MODEL_URI", "models:/house-price-model@champion")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(TRACKING_URI)
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)
    mv = mlflow.MlflowClient().get_model_version_by_alias("house-price-model", "champion")
    state["version"] = mv.version
    state["run_id"] = mv.run_id
    yield
    state.clear()


app = FastAPI(
    title="House Price Prediction API",
    description="Serves the best GradientBoosting model selected from MLflow runs (California Housing).",
    version="1.0.0",
    lifespan=lifespan,
)


class HouseFeatures(BaseModel):
    MedInc: float = Field(..., description="Median income in block group (tens of thousands of USD)")
    HouseAge: float = Field(..., description="Median house age in block group (years)")
    AveRooms: float = Field(..., description="Average number of rooms per household")
    AveBedrms: float = Field(..., description="Average number of bedrooms per household")
    Population: float = Field(..., description="Block group population")
    AveOccup: float = Field(..., description="Average number of household members")
    Latitude: float = Field(..., description="Block group latitude")
    Longitude: float = Field(..., description="Block group longitude")

    model_config = {
        "json_schema_extra": {
            # A new, made-up datapoint that does not appear in the dataset
            "example": {
                "MedInc": 6.25,
                "HouseAge": 18.0,
                "AveRooms": 6.1,
                "AveBedrms": 1.05,
                "Population": 1450.0,
                "AveOccup": 2.8,
                "Latitude": 37.55,
                "Longitude": -121.95,
            }
        }
    }


class Prediction(BaseModel):
    predicted_median_house_value: float = Field(..., description="Prediction in units of $100,000")
    predicted_price_usd: float
    model_name: str
    model_version: str
    run_id: str


@app.get("/")
def root():
    return {"message": "House Price Prediction API. See /docs for the Swagger UI."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state, "model_version": state.get("version")}


@app.post("/predict", response_model=Prediction)
def predict(features: HouseFeatures):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    X = pd.DataFrame([features.model_dump()])
    value = float(state["model"].predict(X)[0])
    return Prediction(
        predicted_median_house_value=round(value, 4),
        predicted_price_usd=round(value * 100_000, 2),
        model_name="house-price-model",
        model_version=str(state["version"]),
        run_id=state["run_id"],
    )
