import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.data import fill_none_categories, load_data, prepare
from src.pipeline import build_preprocessor

BEST_PARAMS = dict(
    n_estimators=900, learning_rate=0.02, max_depth=4,
    subsample=0.6, colsample_bytree=0.5, min_child_weight=1,
    reg_lambda=0.5, random_state=42,
)
MODELS_DIR = Path("models")


def build_model(X):
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("model", XGBRegressor(**BEST_PARAMS)),
    ])


def compute_defaults(raw):
    """Typical value for every raw column, used to fill inputs the API doesn't receive."""
    raw = fill_none_categories(raw).drop(columns=["SalePrice", "Id"])
    defaults = {}
    for col in raw.columns:
        if pd.api.types.is_numeric_dtype(raw[col]):
            defaults[col] = float(raw[col].median())
        else:
            defaults[col] = str(raw[col].mode().iloc[0])
    return defaults


def main():
    raw = load_data("data/train.csv")
    X, y = prepare(raw)

    model = build_model(X)
    model.fit(X, y)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "house_price_model.joblib")
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(
            {"feature_columns": X.columns.tolist(), "defaults": compute_defaults(raw)},
            f, indent=2,
        )
    print("Saved model and metadata. Training rows:", len(X))


if __name__ == "__main__":
    main()