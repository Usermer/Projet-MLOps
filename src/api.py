
import os
import mlflow
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

MODEL_URI = os.getenv(
    "MODEL_URI",
    "models:/CaliforniaHousingMLP/1"
)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5009"
)

@asynccontextmanager
async def lifespan(app: FastAPI):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    print("MLflow URI:", MLFLOW_TRACKING_URI)
    print("Loading model:", MODEL_URI)

    app.state.model = mlflow.pyfunc.load_model(
        MODEL_URI
    )

    print("Model loaded successfully")

    yield

    del app.state.model

app = FastAPI(
    title="California Housing Prediction API",
    version="1.0.0",
    lifespan=lifespan
)

class HousingInput(BaseModel):

    MedInc: float = Field(ge=0)
    HouseAge: float = Field(ge=0)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(ge=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=-90, le=90)
    Longitude: float = Field(ge=-180, le=180)

@app.get("/")
def home():

    return {
        "message": "California Housing Prediction API"
    }

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_uri": MODEL_URI
    }

@app.post("/predict")
def predict(data: HousingInput):

    X = pd.DataFrame([data.model_dump()])

    predictions = app.state.model.predict(X)

    return {
        "prediction_usd": float(predictions[0])
    }