import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import clean_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL = joblib.load(MODELS_DIR / "house_price_model.joblib")
with open(MODELS_DIR / "metadata.json") as f:
    META = json.load(f)


def predict_price(inputs: dict) -> float:
    """inputs: any subset of the raw columns; missing ones use training defaults."""
    row = {**META["defaults"], **inputs}
    df = clean_features(pd.DataFrame([row]))[META["feature_columns"]]
    return float(np.expm1(MODEL.predict(df)[0]))