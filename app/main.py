"""FastAPI application for house price prediction."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODEL_URI = os.getenv(
    "MODEL_URI",
    "models:/house-price-model@champion"
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

UI_FILE = APP_DIR / "static" / "index.html"
DATA_FILE = PROJECT_DIR / "data" / "california_housing.csv"

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

state = {}


# --------------------------------------------------
# Application startup
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Connect to MLflow
    mlflow.set_tracking_uri(TRACKING_URI)

    # Load the champion model
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)

    # Get the current champion version
    client = mlflow.MlflowClient()

    model_version = client.get_model_version_by_alias(
        "house-price-model",
        "champion"
    )

    state["version"] = model_version.version
    state["run_id"] = model_version.run_id

    # Load typical values from the actual training dataset
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_FILE}"
        )

    training_data = pd.read_csv(DATA_FILE)

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in training_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in training dataset: {missing_columns}"
        )

    state["defaults"] = (
        training_data[FEATURE_COLUMNS]
        .median()
        .to_dict()
    )

    print(
        f"Loaded house-price-model version "
        f"{state['version']} successfully."
    )

    yield

    state.clear()


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="House Price Prediction API",
    description=(
        "Estimates neighbourhood median house values "
        "using the champion MLflow model."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# Input validation
# --------------------------------------------------

class HouseFeatures(BaseModel):

    MedInc: float = Field(
        ...,
        gt=0,
        description="Annual median household income in USD"
    )

    HouseAge: float = Field(
        ...,
        ge=0,
        description="Median house age in years"
    )

    AveRooms: float = Field(
        ...,
        gt=0,
        description="Average number of rooms per household"
    )

    AveBedrms: float = Field(
        ...,
        gt=0,
        description="Average number of bedrooms per household"
    )

    Population: float = Field(
        ...,
        ge=0,
        description="Neighbourhood population"
    )

    AveOccup: float = Field(
        ...,
        gt=0,
        description="Average number of people per household"
    )

    Latitude: float = Field(
        ...,
        description="Neighbourhood latitude"
    )

    Longitude: float = Field(
        ...,
        description="Neighbourhood longitude"
    )


# --------------------------------------------------
# Prediction response
# --------------------------------------------------

class Prediction(BaseModel):

    predicted_median_house_value: float

    predicted_price_usd: float

    model_name: str

    model_version: str

    run_id: str


# --------------------------------------------------
# Frontend
# --------------------------------------------------

@app.get("/", include_in_schema=False)
def home():

    if not UI_FILE.exists():
        raise HTTPException(
            status_code=500,
            detail="Frontend file not found."
        )

    return FileResponse(UI_FILE)


# --------------------------------------------------
# Typical values from the training dataset
# --------------------------------------------------

@app.get("/defaults", include_in_schema=False)
def get_defaults():

    if "defaults" not in state:
        raise HTTPException(
            status_code=503,
            detail="Typical values are not available."
        )

    defaults = state["defaults"].copy()

    # The model expects income in units of $10,000.
    # The frontend accepts income in actual dollars.
    defaults["MedInc"] = defaults["MedInc"] * 10_000

    return {
        "source": "California Housing training dataset",
        "values": defaults
    }


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": "model" in state,
        "model_version": state.get("version")
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict", response_model=Prediction)
def predict(features: HouseFeatures):

    if "model" not in state:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded."
        )

    # Convert submitted information into a dictionary
    input_data = features.model_dump()

    # Convert actual annual income into the model's expected units.
    # Example: $62,500 becomes 6.25.
    input_data["MedInc"] = input_data["MedInc"] / 10_000

    # Create model input
    X = pd.DataFrame(
        [input_data],
        columns=FEATURE_COLUMNS
    )

    # Generate prediction
    value = float(
        state["model"].predict(X)[0]
    )

    return Prediction(
        predicted_median_house_value=round(value, 4),
        predicted_price_usd=round(value * 100_000, 2),
        model_name="house-price-model",
        model_version=str(state["version"]),
        run_id=state["run_id"]
    )