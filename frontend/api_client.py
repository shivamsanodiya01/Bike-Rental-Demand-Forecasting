"""HTTP client and local artifact loaders for the Streamlit dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_API_URL = os.getenv("BIKE_API_URL", "http://127.0.0.1:8000")


@st.cache_data(show_spinner=False)
def load_dataset_csv(filename: str) -> pd.DataFrame:
    """Load an original dataset CSV read-only and add a parsed datetime column."""
    df = pd.read_csv(DATASET_DIR / filename)
    df["dteday_dt"] = pd.to_datetime(df["dteday"])
    return df


@st.cache_data(show_spinner=False)
def load_saved_json(relative_path: str) -> dict[str, Any]:
    path = MODELS_DIR / relative_path
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_saved_csv(relative_path: str) -> pd.DataFrame:
    path = MODELS_DIR / relative_path
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def check_api_health(api_url: str) -> dict[str, Any] | None:
    try:
        response = requests.get(f"{api_url.rstrip('/')}/health", timeout=2.5)
        if response.status_code == 200:
            return response.json()
    except requests.RequestException:
        return None
    return None


def fetch_model_info(api_url: str) -> dict[str, Any] | None:
    try:
        response = requests.get(f"{api_url.rstrip('/')}/model-info", timeout=3.0)
        if response.status_code == 200:
            return response.json()
    except requests.RequestException:
        return None
    return None


def request_hourly_prediction(api_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(f"{api_url.rstrip('/')}/predict/hourly", json=payload, timeout=5.0)
    response.raise_for_status()
    return response.json()


def request_hourly_curve(api_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(f"{api_url.rstrip('/')}/predict/hourly/curve", json=payload, timeout=5.0)
    response.raise_for_status()
    return response.json()


def request_daily_prediction(api_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(f"{api_url.rstrip('/')}/predict/daily", json=payload, timeout=5.0)
    response.raise_for_status()
    return response.json()
