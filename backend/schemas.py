"""Pydantic request and response schemas for the FastAPI prediction service."""

from __future__ import annotations

from datetime import date as DateType
from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


class HourlyPredictionRequest(BaseModel):
    """Input payload for single-hour bike rental demand forecasting."""

    dteday: DateType = Field(..., description="Calendar date in YYYY-MM-DD format.")
    hr: int = Field(..., ge=0, le=23, description="Hour of the day (0 to 23).")
    season: int | None = Field(
        default=None,
        ge=1,
        le=4,
        description="Season (1: Spring, 2: Summer, 3: Fall, 4: Winter). Auto-derived from date if omitted.",
    )
    yr: int = Field(
        default=1,
        ge=0,
        le=1,
        description="Year regime indicator (0: 2011 baseline, 1: 2012 ridership level).",
    )
    holiday: int = Field(default=0, ge=0, le=1, description="1 if public holiday, else 0.")
    workingday: int | None = Field(
        default=None,
        ge=0,
        le=1,
        description="1 if neither weekend nor holiday, else 0. Auto-derived from date & holiday if omitted.",
    )
    weathersit: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Weather situation (1: Clear, 2: Mist/Cloudy, 3: Light Rain/Snow, 4: Heavy Rain/Snow).",
    )
    temp_celsius: float = Field(
        ...,
        ge=-15.0,
        le=45.0,
        description="Ambient temperature in Celsius (normalized internally by /41.0).",
    )
    atemp_celsius: float | None = Field(
        default=None,
        ge=-15.0,
        le=50.0,
        description="Feels-like temperature in Celsius (defaults to temp_celsius if omitted).",
    )
    humidity_pct: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Relative humidity percentage (0 to 100).",
    )
    windspeed_kmh: float = Field(
        ...,
        ge=0.0,
        le=67.0,
        description="Wind speed in km/h (0 to 67).",
    )

    @model_validator(mode="after")
    def set_defaults(self) -> "HourlyPredictionRequest":
        if self.atemp_celsius is None:
            self.atemp_celsius = self.temp_celsius
        return self


class DailyPredictionRequest(BaseModel):
    """Input payload for daily bike rental demand forecasting."""

    dteday: DateType = Field(..., description="Calendar date in YYYY-MM-DD format.")
    season: int | None = Field(
        default=None,
        ge=1,
        le=4,
        description="Season (1: Spring, 2: Summer, 3: Fall, 4: Winter). Auto-derived from date if omitted.",
    )
    yr: int = Field(
        default=1,
        ge=0,
        le=1,
        description="Year regime indicator (0: 2011 baseline, 1: 2012 ridership level).",
    )
    holiday: int = Field(default=0, ge=0, le=1, description="1 if public holiday, else 0.")
    workingday: int | None = Field(
        default=None,
        ge=0,
        le=1,
        description="1 if neither weekend nor holiday, else 0. Auto-derived from date & holiday if omitted.",
    )
    weathersit: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Weather situation (1: Clear, 2: Mist/Cloudy, 3: Light Rain/Snow).",
    )
    temp_celsius: float = Field(
        ...,
        ge=-15.0,
        le=45.0,
        description="Average daily temperature in Celsius.",
    )
    atemp_celsius: float | None = Field(
        default=None,
        ge=-15.0,
        le=50.0,
        description="Average feeling temperature in Celsius (defaults to temp_celsius if omitted).",
    )
    humidity_pct: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Average relative humidity percentage (0 to 100).",
    )
    windspeed_kmh: float = Field(
        ...,
        ge=0.0,
        le=67.0,
        description="Average wind speed in km/h (0 to 67).",
    )

    @model_validator(mode="after")
    def set_defaults(self) -> "DailyPredictionRequest":
        if self.atemp_celsius is None:
            self.atemp_celsius = self.temp_celsius
        return self


class HourlyCurveRequest(BaseModel):
    """Input payload for generating a 24-hour demand curve for a given date & weather profile."""

    dteday: DateType
    season: int | None = Field(default=None, ge=1, le=4)
    yr: int = Field(default=1, ge=0, le=1)
    holiday: int = Field(default=0, ge=0, le=1)
    workingday: int | None = Field(default=None, ge=0, le=1)
    weathersit: int = Field(default=1, ge=1, le=4)
    temp_celsius: float = Field(..., ge=-15.0, le=45.0)
    atemp_celsius: float | None = Field(default=None, ge=-15.0, le=50.0)
    humidity_pct: float = Field(..., ge=0.0, le=100.0)
    windspeed_kmh: float = Field(..., ge=0.0, le=67.0)

    @model_validator(mode="after")
    def set_defaults(self) -> "HourlyCurveRequest":
        if self.atemp_celsius is None:
            self.atemp_celsius = self.temp_celsius
        return self


class PredictionResponse(BaseModel):
    """Standard prediction output returned by hourly and daily endpoints."""

    granularity: Literal["hourly", "daily"]
    predicted_count: int
    predicted_raw: float
    demand_level: str
    model_name: str
    resolved_features: dict[str, Any]


class HourlyCurvePoint(BaseModel):
    """Single hourly point in a 24-hour demand curve."""

    hr: int
    predicted_count: int
    predicted_raw: float
    demand_level: str


class HourlyCurveResponse(BaseModel):
    """24-hour forecast series response."""

    dteday: str
    model_name: str
    total_predicted_24h: int
    peak_hour: int
    peak_count: int
    curve: list[HourlyCurvePoint]


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok", "degraded"]
    hourly_model_loaded: bool
    daily_model_loaded: bool
    hourly_model_name: str | None = None
    daily_model_name: str | None = None
