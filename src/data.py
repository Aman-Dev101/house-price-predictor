import numpy as np
import pandas as pd
from src.features import add_features

# In this dataset NaN means "the house doesn't have this feature"
NONE_COLS = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
    "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
    "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature", "MasVnrType",
]


def load_data(path="data/train.csv"):
    return pd.read_csv(path)


def remove_outliers(df):
    """Drop the huge-area, low-price houses we spotted in EDA."""
    mask = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000)
    return df[~mask].reset_index(drop=True)


def fill_none_categories(df):
    df = df.copy()
    for col in NONE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("None")
    return df


def clean_features(df):
    """Cleaning that must happen at BOTH training and prediction time."""
    df = fill_none_categories(df)
    df = add_features(df)
    df["MSSubClass"] = df["MSSubClass"].astype(int).astype(str)
    return df


def prepare(df):
    """Raw training dataframe -> (X, y) where y is log(1 + SalePrice)."""
    df = remove_outliers(df)
    y = np.log1p(df["SalePrice"])
    X = clean_features(df).drop(columns=["SalePrice", "Id"])
    return X, y