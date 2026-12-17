"""Model loading, feature resolution, and inference service for FastAPI."""

from __future__ import annotations

from datetime import date as DateType
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from backend.schemas import DailyPredictionRequest, HourlyCurveRequest, HourlyPredictionRequest
from src.config import ATEMP_MAX_C, HUM_MAX_PCT, MODELS_DIR, TEMP_MAX_C, WINDSPEED_MAX
from src.evaluation.metrics import clip_predictions


def _derive_season_from_date(d: DateType) -> int:
    """Map calendar date to Capital Bikeshare season encoding (1:Spring..4:Winter)."""
    m, day = d.month, d.day
    if (m == 3 and day >= 21) or m in (4, 5) or (m == 6 and day < 21):
        return 2  # Summer in UCI bike sharing encoding
    if (m == 6 and day >= 21) or m in (7, 8) or (m == 9 and day < 23):
        return 3  # Fall
    if (m == 9 and day >= 23) or m in (10, 11) or (m == 12 and day < 21):
        return 4  # Winter
    return 1  # Spring (Dec 21 - Mar 20)


def _derive_dataset_weekday(d: DateType) -> int:
    """Convert Python weekday (Mon=0..Sun=6) to UCI dataset weekday (Sun=0..Sat=6)."""
    return (d.weekday() + 1) % 7


def _classify_demand(count: float, granularity: str) -> str:
    """Assign human-readable demand tier based on historical dataset quartiles."""
    if granularity == "hourly":
        if count < 50:
            return "Low"
        if count < 150:
            return "Moderate"
        if count < 320:
            return "High"
        return "Peak"
    if count < 2500:
        return "Low"
    if count < 4500:
        return "Moderate"
    if count < 6200:
        return "High"
    return "Peak"


class BikeDemandPredictorService:
    """Singleton-style service managing trained hourly and daily model pipelines."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.hourly_model: Any | None = None
        self.daily_model: Any | None = None
        self.hourly_metadata: dict[str, Any] = {}
        self.daily_metadata: dict[str, Any] = {}
        self.hourly_comparison: list[dict[str, Any]] = []
        self.daily_comparison: list[dict[str, Any]] = []
        self.hourly_feature_importance: list[dict[str, Any]] = []
        self.daily_feature_importance: list[dict[str, Any]] = []
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load serialized pipelines, metadata, comparisons, and feature importances."""
        for gran in ("hourly", "daily"):
            g_dir = self.models_dir / gran
            model_path = g_dir / "best_model.joblib"
            meta_path = g_dir / "metadata.json"
            comp_path = g_dir / "comparison.csv"
            fi_path = g_dir / "feature_importance.csv"

            if model_path.exists():
                loaded_model = joblib.load(model_path)
                setattr(self, f"{gran}_model", loaded_model)
            if meta_path.exists():
                setattr(self, f"{gran}_metadata", json.loads(meta_path.read_text(encoding="utf-8")))
            if comp_path.exists():
                setattr(
                    self,
                    f"{gran}_comparison",
                    pd.read_csv(comp_path).replace({np.nan: None}).to_dict(orient="records"),
                )
            if fi_path.exists():
                setattr(
                    self,
                    f"{gran}_feature_importance",
                    pd.read_csv(fi_path).head(25).to_dict(orient="records"),
                )

    def _build_raw_row(
        self,
        dteday: DateType,
        season: int | None,
        yr: int,
        holiday: int,
        workingday: int | None,
        weathersit: int,
        temp_celsius: float,
        atemp_celsius: float,
        humidity_pct: float,
        windspeed_kmh: float,
        hr: int | None = None,
    ) -> dict[str, Any]:
        dataset_weekday = _derive_dataset_weekday(dteday)
        resolved_season = season if season is not None else _derive_season_from_date(dteday)
        is_weekend = dataset_weekday in (0, 6)
        resolved_workingday = (
            workingday
            if workingday is not None
            else (0 if (holiday == 1 or is_weekend) else 1)
        )

        row: dict[str, Any] = {
            "dteday": dteday.isoformat(),
            "season": int(resolved_season),
            "yr": int(yr),
            "mnth": int(dteday.month),
            "holiday": int(holiday),
            "weekday": int(dataset_weekday),
            "workingday": int(resolved_workingday),
            "weathersit": int(weathersit),
            "temp": round(float(np.clip(temp_celsius / TEMP_MAX_C, 0.0, 1.2)), 6),
            "atemp": round(float(np.clip(atemp_celsius / ATEMP_MAX_C, 0.0, 1.2)), 6),
            "hum": round(float(np.clip(humidity_pct / HUM_MAX_PCT, 0.0, 1.0)), 6),
            "windspeed": round(float(np.clip(windspeed_kmh / WINDSPEED_MAX, 0.0, 1.0)), 6),
        }
        if hr is not None:
            row["hr"] = int(hr)
        return row

    def predict_hourly(self, req: HourlyPredictionRequest) -> dict[str, Any]:
        """Predict hourly bike rental demand from validated API payload."""
        if self.hourly_model is None:
            raise RuntimeError("Hourly forecasting model is not loaded.")

        row = self._build_raw_row(
            dteday=req.dteday,
            season=req.season,
            yr=req.yr,
            holiday=req.holiday,
            workingday=req.workingday,
            weathersit=req.weathersit,
            temp_celsius=req.temp_celsius,
            atemp_celsius=req.atemp_celsius if req.atemp_celsius is not None else req.temp_celsius,
            humidity_pct=req.humidity_pct,
            windspeed_kmh=req.windspeed_kmh,
            hr=req.hr,
        )
        df = pd.DataFrame([row])
        pred_raw = float(clip_predictions(self.hourly_model.predict(df))[0])
        pred_int = int(round(pred_raw))

        return {
            "granularity": "hourly",
            "predicted_count": pred_int,
            "predicted_raw": round(pred_raw, 2),
            "demand_level": _classify_demand(pred_raw, "hourly"),
            "model_name": self.hourly_metadata.get("best_model_name", "Unknown"),
            "resolved_features": row,
        }

    def predict_hourly_curve(self, req: HourlyCurveRequest) -> dict[str, Any]:
        """Predict 24 hourly demand points (hr 0..23) for a selected date & weather scenario."""
        if self.hourly_model is None:
            raise RuntimeError("Hourly forecasting model is not loaded.")

        rows = [
            self._build_raw_row(
                dteday=req.dteday,
                season=req.season,
                yr=req.yr,
                holiday=req.holiday,
                workingday=req.workingday,
                weathersit=req.weathersit,
                temp_celsius=req.temp_celsius,
                atemp_celsius=req.atemp_celsius if req.atemp_celsius is not None else req.temp_celsius,
                humidity_pct=req.humidity_pct,
                windspeed_kmh=req.windspeed_kmh,
                hr=hour,
            )
            for hour in range(24)
        ]
        df = pd.DataFrame(rows)
        preds = clip_predictions(self.hourly_model.predict(df))

        curve = [
            {
                "hr": hour,
                "predicted_count": int(round(float(val))),
                "predicted_raw": round(float(val), 2),
                "demand_level": _classify_demand(float(val), "hourly"),
            }
            for hour, val in enumerate(preds)
        ]
        peak = max(curve, key=lambda item: item["predicted_count"])

        return {
            "dteday": req.dteday.isoformat(),
            "model_name": self.hourly_metadata.get("best_model_name", "Unknown"),
            "total_predicted_24h": int(sum(p["predicted_count"] for p in curve)),
            "peak_hour": peak["hr"],
            "peak_count": peak["predicted_count"],
            "curve": curve,
        }

    def predict_daily(self, req: DailyPredictionRequest) -> dict[str, Any]:
        """Predict daily bike rental demand from validated API payload."""
        if self.daily_model is None:
            raise RuntimeError("Daily forecasting model is not loaded.")

        row = self._build_raw_row(
            dteday=req.dteday,
            season=req.season,
            yr=req.yr,
            holiday=req.holiday,
            workingday=req.workingday,
            weathersit=req.weathersit,
            temp_celsius=req.temp_celsius,
            atemp_celsius=req.atemp_celsius if req.atemp_celsius is not None else req.temp_celsius,
            humidity_pct=req.humidity_pct,
            windspeed_kmh=req.windspeed_kmh,
            hr=None,
        )
        df = pd.DataFrame([row])
        pred_raw = float(clip_predictions(self.daily_model.predict(df))[0])
        pred_int = int(round(pred_raw))

        return {
            "granularity": "daily",
            "predicted_count": pred_int,
            "predicted_raw": round(pred_raw, 2),
            "demand_level": _classify_demand(pred_raw, "daily"),
            "model_name": self.daily_metadata.get("best_model_name", "Unknown"),
            "resolved_features": row,
        }

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata, benchmark comparisons, and feature importances."""
        return {
            "hourly": {
                "metadata": self.hourly_metadata,
                "comparison": self.hourly_comparison,
                "top_features": self.hourly_feature_importance,
            },
            "daily": {
                "metadata": self.daily_metadata,
                "comparison": self.daily_comparison,
                "top_features": self.daily_feature_importance,
            },
        }
