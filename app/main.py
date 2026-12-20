from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import HouseFeatures, PredictionResponse
from src.predict import predict_price

BASE_DIR = Path(__file__).resolve().parent
TYPICAL_ERROR = 0.08  # about the cross-validated MAPE (7.8%)

app = FastAPI(
    title="House Price Predictor",
    description="XGBoost model trained on the Ames, Iowa housing dataset (2006-2010 sales).",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    price = round(predict_price(features.to_model_inputs()), -2)
    return PredictionResponse(
        predicted_price=price,
        estimated_low=round(price * (1 - TYPICAL_ERROR), -2),
        estimated_high=round(price * (1 + TYPICAL_ERROR), -2),
    )