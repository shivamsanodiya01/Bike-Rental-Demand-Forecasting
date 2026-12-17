"""FastAPI application serving hourly and daily bike rental demand forecasts."""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.predictor import BikeDemandPredictorService
from backend.schemas import (
    DailyPredictionRequest,
    HealthResponse,
    HourlyCurveRequest,
    HourlyCurveResponse,
    HourlyPredictionRequest,
    PredictionResponse,
)

predictor_service = BikeDemandPredictorService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    predictor_service.load_artifacts()
    yield


app = FastAPI(
    title="Bike Rental Demand Forecasting API",
    description="REST API serving trained hourly and daily bike-sharing demand forecasting models.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service and model loading status."""
    hourly_ok = predictor_service.hourly_model is not None
    daily_ok = predictor_service.daily_model is not None
    return HealthResponse(
        status="ok" if (hourly_ok and daily_ok) else "degraded",
        hourly_model_loaded=hourly_ok,
        daily_model_loaded=daily_ok,
        hourly_model_name=predictor_service.hourly_metadata.get("best_model_name"),
        daily_model_name=predictor_service.daily_metadata.get("best_model_name"),
    )


@app.get("/model-info", tags=["Models"])
def model_info() -> dict:
    """Return metadata, evaluation metrics, and top feature importances for both models."""
    if predictor_service.hourly_model is None and predictor_service.daily_model is None:
        raise HTTPException(status_code=503, detail="No trained models are currently loaded.")
    return predictor_service.get_model_info()


@app.post("/predict/hourly", response_model=PredictionResponse, tags=["Prediction"])
def predict_hourly(payload: HourlyPredictionRequest) -> PredictionResponse:
    """Predict rental demand for a single hour."""
    try:
        result = predictor_service.predict_hourly(payload)
        return PredictionResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction error: {exc}") from exc


@app.post("/predict/hourly/curve", response_model=HourlyCurveResponse, tags=["Prediction"])
def predict_hourly_curve(payload: HourlyCurveRequest) -> HourlyCurveResponse:
    """Predict rental demand across all 24 hours (0..23) for a date and weather scenario."""
    try:
        result = predictor_service.predict_hourly_curve(payload)
        return HourlyCurveResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Curve prediction error: {exc}") from exc


@app.post("/predict/daily", response_model=PredictionResponse, tags=["Prediction"])
def predict_daily(payload: DailyPredictionRequest) -> PredictionResponse:
    """Predict total daily rental demand."""
    try:
        result = predictor_service.predict_daily(payload)
        return PredictionResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction error: {exc}") from exc
