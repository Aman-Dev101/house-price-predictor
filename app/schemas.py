from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Neighborhood = Literal[
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor",
    "Edwards", "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NAmes", "NPkVill",
    "NWAmes", "NoRidge", "NridgHt", "OldTown", "SWISU", "Sawyer", "SawyerW",
    "Somerst", "StoneBr", "Timber", "Veenker",
]


class HouseFeatures(BaseModel):
    overall_qual: int = Field(..., ge=1, le=10, description="Material and finish quality, 1 (very poor) to 10 (excellent)")
    overall_cond: int = Field(5, ge=1, le=10, description="Overall condition, 1 to 10")
    first_flr_sf: int = Field(..., gt=0, le=5000, description="First floor area (sq ft)")
    second_flr_sf: int = Field(0, ge=0, le=3000, description="Second floor area (sq ft), 0 if none")
    total_bsmt_sf: int = Field(0, ge=0, le=6000, description="Basement area (sq ft), 0 if none")
    year_built: int = Field(..., ge=1872, le=2010)
    year_remodeled: Optional[int] = Field(None, ge=1950, le=2010, description="Leave empty if never remodeled")
    full_bath: int = Field(..., ge=0, le=4)
    half_bath: int = Field(0, ge=0, le=2)
    bedrooms: int = Field(..., ge=0, le=8)
    garage_cars: int = Field(0, ge=0, le=4, description="Garage capacity in cars, 0 if none")
    lot_area: int = Field(..., ge=1000, le=100000, description="Lot size (sq ft)")
    neighborhood: Neighborhood

    model_config = {
        "json_schema_extra": {
            "example": {
                "overall_qual": 7, "overall_cond": 5,
                "first_flr_sf": 1200, "second_flr_sf": 600, "total_bsmt_sf": 800,
                "year_built": 2000, "year_remodeled": None,
                "full_bath": 2, "half_bath": 1, "bedrooms": 3,
                "garage_cars": 2, "lot_area": 9000, "neighborhood": "NAmes",
            }
        }
    }

    @model_validator(mode="after")
    def check_years(self):
        if self.year_remodeled is not None and self.year_remodeled < self.year_built:
            raise ValueError("year_remodeled cannot be before year_built")
        return self

    def to_model_inputs(self) -> dict:
        """Map friendly inputs to the raw dataset columns the model expects."""
        data = {
            "OverallQual": self.overall_qual,
            "OverallCond": self.overall_cond,
            "1stFlrSF": self.first_flr_sf,
            "2ndFlrSF": self.second_flr_sf,
            "GrLivArea": self.first_flr_sf + self.second_flr_sf,
            "TotalBsmtSF": self.total_bsmt_sf,
            "YearBuilt": self.year_built,
            "YearRemodAdd": self.year_remodeled or self.year_built,
            "FullBath": self.full_bath,
            "HalfBath": self.half_bath,
            "BedroomAbvGr": self.bedrooms,
            "GarageCars": self.garage_cars,
            "GarageArea": self.garage_cars * 240,  # rough estimate: ~240 sq ft per car
            "LotArea": self.lot_area,
            "Neighborhood": self.neighborhood,
        }
        if self.garage_cars == 0:
            data.update({k: "None" for k in
                         ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]})
        if self.total_bsmt_sf == 0:
            data.update({k: "None" for k in
                         ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]})
        return data


class PredictionResponse(BaseModel):
    predicted_price: float
    estimated_low: float
    estimated_high: float