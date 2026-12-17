"""Central configuration, file paths, and dataset schemas."""

from pathlib import Path
from typing import Literal

Granularity = Literal["hourly", "daily"]

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
MODELS_DIR: Path = PROJECT_ROOT / "models"

DAY_DATA_PATH: Path = DATASET_DIR / "day.csv"
HOUR_DATA_PATH: Path = DATASET_DIR / "hour.csv"

# Chronological train/test boundary (~79.1% train, ~20.9% out-of-time test)
# Train: 2011-01-01 .. 2012-07-31 | Test: 2012-08-01 .. 2012-12-31
DEFAULT_SPLIT_DATE: str = "2012-08-01"

# Target, leakage, and identifier columns
TARGET_COLUMN: str = "cnt"
LEAKAGE_COLUMNS: tuple[str, ...] = ("casual", "registered")
IDENTIFIER_COLUMNS: tuple[str, ...] = ("instant", "dteday")

# Dataset normalization scales documented in dataset/Readme.txt
TEMP_MAX_C: float = 41.0
ATEMP_MAX_C: float = 50.0
HUM_MAX_PCT: float = 100.0
WINDSPEED_MAX: float = 67.0

# Required raw model inputs (excluding target, leakage, and instant)
DAILY_REQUIRED_FEATURES: tuple[str, ...] = (
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)

HOURLY_REQUIRED_FEATURES: tuple[str, ...] = (
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)

# Fixed category domains from dataset/Readme.txt for safe OneHotEncoding
SEASON_CATEGORIES: list[int] = [1, 2, 3, 4]
WEATHERSIT_CATEGORIES: list[int] = [1, 2, 3, 4]
WEEKDAY_CATEGORIES: list[int] = [0, 1, 2, 3, 4, 5, 6]
HOUR_CATEGORIES: list[int] = list(range(24))
