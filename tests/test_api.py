import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

BASE = {
    "overall_qual": 7, "overall_cond": 5,
    "first_flr_sf": 1200, "second_flr_sf": 600, "total_bsmt_sf": 800,
    "year_built": 2000, "full_bath": 2, "half_bath": 1, "bedrooms": 3,
    "garage_cars": 2, "lot_area": 9000, "neighborhood": "NAmes",
}


def price(**overrides):
    r = client.post("/predict", json={**BASE, **overrides})
    assert r.status_code == 200
    return r.json()["predicted_price"]


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_home_page_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_prediction_is_reasonable():
    body = client.post("/predict", json=BASE).json()
    assert 30_000 < body["predicted_price"] < 800_000
    assert body["estimated_low"] < body["predicted_price"] < body["estimated_high"]


def test_higher_quality_costs_more():
    assert price(overall_qual=9) > price(overall_qual=4)


def test_larger_house_costs_more():
    assert price(first_flr_sf=1800) > price(first_flr_sf=900)


def test_house_without_garage_or_basement_works():
    assert price(garage_cars=0, total_bsmt_sf=0) > 0


@pytest.mark.parametrize("bad", [
    {"overall_qual": 11},
    {"neighborhood": "Atlantis"},
    {"year_built": 2030},
    {"first_flr_sf": -5},
    {"year_built": 2000, "year_remodeled": 1990},
])
def test_invalid_input_rejected(bad):
    r = client.post("/predict", json={**BASE, **bad})
    assert r.status_code == 422