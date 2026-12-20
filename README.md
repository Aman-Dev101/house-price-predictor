# 🏠 House Price Predictor

An end-to-end machine learning project: predicts house sale prices from property
details using XGBoost, explains predictions with SHAP, and serves them through a
FastAPI service with a web form. Containerized with Docker and deployed on Render.

**🔗 Live demo:** <your-render-url>
*(Hosted on Render's free tier: the first request after inactivity can take about a minute.)*

![App screenshot](reports/figures/app_screenshot.png)

## Results

Evaluated with 5-fold cross-validation on the Kaggle Ames Housing dataset
(~1,450 houses after removing outliers). Metrics below use out-of-fold
predictions converted back to dollars.

| Metric | Value |
|---|---|
| R² | 0.927 |
| MAE | $13,374 |
| RMSE | $21,399 |
| MAPE | 7.8% |

Model comparison (RMSE on log price, lower is better):

| Model | RMSE (log) |
|---|---|
| Mean baseline | 0.3993 |
| Ridge | 0.1143 |
| XGBoost | 0.1151 |
| **XGBoost (tuned)** | **0.1116** |

Ridge and untuned XGBoost are effectively tied (the difference is smaller than
the fold-to-fold variation), which is common on a dataset this small.

![Actual vs predicted](reports/figures/actual_vs_predicted.png)

## Key findings
- Prices are right-skewed, so the model is trained on `log(1 + SalePrice)`.
- In this dataset a missing value often means "the house doesn't have it"
  (no pool, no alley), so these are filled with `"None"` instead of the mode.
- Engineered features (`TotalSF`, `TotalBath`, house age) rank among the
  most influential features in SHAP.
- Errors grow with price: the model underpredicts houses above ~$450K,
  where training data is sparse.

![SHAP summary](reports/figures/shap_summary.png)

## Approach
1. **EDA** of the target, missing values, correlations and outliers (`notebooks/01_eda.ipynb`)
2. **Cleaning and feature engineering** in reusable modules under `src/`
3. **Leakage-safe preprocessing** with a scikit-learn `Pipeline` + `ColumnTransformer`
4. **Modeling:** baseline → Ridge → XGBoost, with `RandomizedSearchCV` tuning (`notebooks/02_modeling.ipynb`)
5. **Evaluation and explainability** in dollars, residuals and SHAP (`notebooks/03_evaluation.ipynb`)
6. **Serving:** FastAPI with Pydantic validation, a web form, pytest tests, Docker

## Project structure
```
├── app/            FastAPI app, request schema, web form
├── src/            data cleaning, features, pipeline, training, prediction
├── notebooks/      EDA, modeling, evaluation
├── models/         trained model + metadata
├── reports/        figures and results
├── tests/          API tests
├── Dockerfile
└── requirements.txt / requirements-prod.txt
```

## Run locally
```bash
git clone https://github.com/<your-username>/house-price-predictor.git
cd house-price-predictor
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 (form) or http://127.0.0.1:8000/docs (API docs).

**With Docker:**
```bash
docker build -t house-price-api .
docker run -p 8000:8000 house-price-api
```

**Retrain the model:** download `train.csv` from the Kaggle competition
[House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)
into `data/`, then run `python -m src.train`.

**Run the tests:** `python -m pytest -q`

## API example
```bash
curl -X POST <your-render-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"overall_qual": 7, "first_flr_sf": 1200, "second_flr_sf": 600,
       "total_bsmt_sf": 800, "year_built": 2000, "full_bath": 2,
       "bedrooms": 3, "garage_cars": 2, "lot_area": 9000, "neighborhood": "NAmes"}'
```
```json
{"predicted_price": 000000.0, "estimated_low": 000000.0, "estimated_high": 000000.0}
```
*(Replace the response with what you actually get.)*

## Limitations
- Trained on sales from one city (Ames, Iowa) between 2006 and 2010. It does
  **not** reflect current prices or other markets, so year inputs are capped at 2010.
- Weaker on luxury homes (above ~$450K) because of limited training data.
- The "rough range" shown in the app is the model's typical cross-validated
  error (about 8%), not a statistical confidence interval.
- Hyperparameters were tuned on the same CV folds used for evaluation, so
  metrics may be slightly optimistic. A separate held-out test set would be stricter.
- The API accepts about 13 key features. The remaining dataset columns are
  filled with typical training values.

## Possible improvements
- Blend Ridge and XGBoost
- Group rare categories in the encoder
- Add prediction intervals (e.g. quantile regression)
- Add a held-out test split and CI

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, FastAPI, Pydantic, pytest, Docker, Render