
from fastapi import FastAPI, HTTPException
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Global CO2 Emissions Forecasting API",
    description="Predict CO2 emissions by country and globally"
)

# Sample data for demonstration.
# Replace with World Bank data through the ingestion script.
data = pd.DataFrame({
    "country": ["India"] * 6 + ["USA"] * 6,
    "year": list(range(2015, 2021)) * 2,
    "emissions": [
        1.7, 1.8, 1.8, 1.9, 1.9, 1.8,
        15.5, 15.1, 14.8, 14.5, 14.2, 13.8
    ]
})

models = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),
    "baseline": DummyRegressor(strategy="mean")
}

def train_models():
    for country in data["country"].unique():
        subset = data[data["country"] == country]
        X = subset[["year"]]
        y = subset["emissions"]

        for model in models.values():
            model.fit(X, y)

    logger.info("Models trained successfully")

train_models()

@app.get("/")
def home():
    return {"message": "CO2 Forecasting API is running"}

@app.get("/countries")
def countries():
    return {"countries": sorted(data["country"].unique().tolist())}

@app.get("/predict/{country}")
def predict(country: str, year: int = 2025):
    subset = data[data["country"].str.lower() == country.lower()]

    if subset.empty:
        raise HTTPException(
            status_code=404,
            detail="Country not found"
        )

    X = subset[["year"]]
    y = subset["emissions"]

    model = LinearRegression()
    model.fit(X, y)

    prediction = model.predict(pd.DataFrame({"year": [year]}))[0]

    logger.info("Prediction requested for %s", country)

    return {
        "country": country,
        "year": year,
        "predicted_emissions": round(float(prediction), 3)
    }

@app.get("/predict/global/all")
def global_prediction(year: int = 2025):
    predictions = {}

    for country in data["country"].unique():
        subset = data[data["country"] == country]
        model = LinearRegression()
        model.fit(subset[["year"]], subset["emissions"])

        value = model.predict(
            pd.DataFrame({"year": [year]})
        )[0]

        predictions[country] = round(float(value), 3)

    return {
        "year": year,
        "country_predictions": predictions,
        "global_total": round(sum(predictions.values()), 3)
    }
