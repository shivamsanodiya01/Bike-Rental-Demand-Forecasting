"""Leak-free scikit-learn feature engineering transformer for hourly and daily bike demand."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.config import (
    DAILY_REQUIRED_FEATURES,
    HOURLY_REQUIRED_FEATURES,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    Granularity,
)

# Feature groups output by BikeFeatureEngineer (used by ColumnTransformer in preprocessing.py)
COMMON_NUMERIC_FEATURES: tuple[str, ...] = (
    "temp",
    "hum",
    "windspeed",
    "temp_atemp_diff",
    "temp_hum_interaction",
    "temp_sq",
    "mnth_sin",
    "mnth_cos",
    "weekday_sin",
    "weekday_cos",
    "day_of_year_sin",
    "day_of_year_cos",
)

HOURLY_NUMERIC_FEATURES: tuple[str, ...] = (
    *COMMON_NUMERIC_FEATURES,
    "hr_sin",
    "hr_cos",
)

DAILY_NUMERIC_FEATURES: tuple[str, ...] = COMMON_NUMERIC_FEATURES

COMMON_CATEGORICAL_FEATURES: tuple[str, ...] = ("season", "weathersit", "weekday")
HOURLY_CATEGORICAL_FEATURES: tuple[str, ...] = (*COMMON_CATEGORICAL_FEATURES, "hr")
DAILY_CATEGORICAL_FEATURES: tuple[str, ...] = COMMON_CATEGORICAL_FEATURES

COMMON_BINARY_FEATURES: tuple[str, ...] = (
    "yr",
    "holiday",
    "workingday",
    "is_weekend",
    "is_windspeed_zero",
    "is_adverse_weather",
)

HOURLY_BINARY_FEATURES: tuple[str, ...] = (
    *COMMON_BINARY_FEATURES,
    "is_rush_hour",
    "is_working_commute_morning",
    "is_working_commute_evening",
    "is_weekend_afternoon",
)

DAILY_BINARY_FEATURES: tuple[str, ...] = COMMON_BINARY_FEATURES


def get_engineered_feature_groups(
    granularity: Granularity,
) -> tuple[list[str], list[str], list[str]]:
    """Return (numeric_cols, categorical_cols, binary_cols) emitted by BikeFeatureEngineer."""
    if granularity == "hourly":
        return (
            list(HOURLY_NUMERIC_FEATURES),
            list(HOURLY_CATEGORICAL_FEATURES),
            list(HOURLY_BINARY_FEATURES),
        )
    if granularity == "daily":
        return (
            list(DAILY_NUMERIC_FEATURES),
            list(DAILY_CATEGORICAL_FEATURES),
            list(DAILY_BINARY_FEATURES),
        )
    raise ValueError(f"Unsupported granularity '{granularity}'. Expected 'hourly' or 'daily'.")


class BikeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-driven feature transformer for Capital Bikeshare demand forecasting.

    - Learns non-zero training medians for humidity and windspeed during fit() to avoid leakage.
    - Removes leakage columns ('casual', 'registered', 'cnt') and raw 'instant' / 'dteday' / 'atemp'.
    - Generates cyclical encodings, thermal interactions, and hourly commuting indicators.
    """

    def __init__(self, granularity: Granularity = "hourly", impute_zero_windspeed: bool = True) -> None:
        self.granularity = granularity
        self.impute_zero_windspeed = impute_zero_windspeed

    def _required_columns(self) -> tuple[str, ...]:
        if self.granularity == "hourly":
            return HOURLY_REQUIRED_FEATURES
        if self.granularity == "daily":
            return DAILY_REQUIRED_FEATURES
        raise ValueError(f"Unsupported granularity '{self.granularity}'. Expected 'hourly' or 'daily'.")

    def _validate_input(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BikeFeatureEngineer expects a pandas DataFrame as input.")
        required = self._required_columns()
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing required columns for {self.granularity}: {missing}")
        return X.copy()

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "BikeFeatureEngineer":
        df = self._validate_input(X)

        positive_hum = df.loc[df["hum"] > 0, "hum"]
        self.hum_median_: float = float(positive_hum.median()) if not positive_hum.empty else 0.62

        positive_wind = df.loc[df["windspeed"] > 0, "windspeed"]
        self.windspeed_median_: float = float(positive_wind.median()) if not positive_wind.empty else 0.19

        num_cols, cat_cols, bin_cols = get_engineered_feature_groups(self.granularity)
        self.feature_names_out_: np.ndarray = np.array(num_cols + cat_cols + bin_cols, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["hum_median_", "windspeed_median_", "feature_names_out_"])
        df = self._validate_input(X)

        # Explicitly drop leakage/identifier columns if accidentally passed
        drop_cols = [col for col in (*LEAKAGE_COLUMNS, TARGET_COLUMN, "instant") if col in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        # Sensor artifact handling (learned on training data only)
        df["is_windspeed_zero"] = (df["windspeed"] <= 0).astype(int)
        df["hum"] = df["hum"].where(df["hum"] > 0, self.hum_median_)
        if self.impute_zero_windspeed:
            df["windspeed"] = df["windspeed"].where(df["windspeed"] > 0, self.windspeed_median_)

        # Weather & thermal features (replaces redundant 'atemp' with 'temp_atemp_diff')
        df["temp_atemp_diff"] = df["temp"] - df["atemp"]
        df["temp_hum_interaction"] = df["temp"] * df["hum"]
        df["temp_sq"] = df["temp"] ** 2
        df["is_adverse_weather"] = (df["weathersit"] >= 3).astype(int)

        # Calendar & cyclical features
        df["is_weekend"] = df["weekday"].isin([0, 6]).astype(int)
        df["mnth_sin"] = np.sin(2.0 * np.pi * (df["mnth"] - 1) / 12.0)
        df["mnth_cos"] = np.cos(2.0 * np.pi * (df["mnth"] - 1) / 12.0)
        df["weekday_sin"] = np.sin(2.0 * np.pi * df["weekday"] / 7.0)
        df["weekday_cos"] = np.cos(2.0 * np.pi * df["weekday"] / 7.0)

        if "dteday" in df.columns and df["dteday"].notna().all():
            day_of_year = pd.to_datetime(df["dteday"]).dt.day_of_year.astype(float)
        else:
            # Approximate mid-month day of year when serving without dteday
            day_of_year = (df["mnth"].astype(float) - 0.5) * 30.4375

        df["day_of_year_sin"] = np.sin(2.0 * np.pi * (day_of_year - 1.0) / 365.25)
        df["day_of_year_cos"] = np.cos(2.0 * np.pi * (day_of_year - 1.0) / 365.25)

        if self.granularity == "hourly":
            df["hr_sin"] = np.sin(2.0 * np.pi * df["hr"] / 24.0)
            df["hr_cos"] = np.cos(2.0 * np.pi * df["hr"] / 24.0)

            working = df["workingday"] == 1
            df["is_working_commute_morning"] = (working & df["hr"].isin([7, 8, 9])).astype(int)
            df["is_working_commute_evening"] = (working & df["hr"].isin([17, 18, 19])).astype(int)
            df["is_rush_hour"] = (
                (df["is_working_commute_morning"] == 1) | (df["is_working_commute_evening"] == 1)
            ).astype(int)
            df["is_weekend_afternoon"] = ((~working) & df["hr"].between(10, 17)).astype(int)

        ordered_cols = list(self.feature_names_out_)
        return df[ordered_cols].reset_index(drop=True)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return engineered output feature names in deterministic column order."""
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_
