"""Read-only dataset loading, integrity validation, and chronological splitting."""

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from src.config import (
    DAILY_REQUIRED_FEATURES,
    DAY_DATA_PATH,
    DEFAULT_SPLIT_DATE,
    HOUR_DATA_PATH,
    HOURLY_REQUIRED_FEATURES,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    Granularity,
)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Container for leak-free chronological train/test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_dates: pd.Series
    test_dates: pd.Series


def get_dataset_path(granularity: Granularity) -> Path:
    """Return the read-only CSV path for the requested granularity."""
    if granularity == "hourly":
        return HOUR_DATA_PATH
    if granularity == "daily":
        return DAY_DATA_PATH
    raise ValueError(f"Unsupported granularity '{granularity}'. Expected 'hourly' or 'daily'.")


def get_required_features(granularity: Granularity) -> tuple[str, ...]:
    """Return the required raw input feature names for a granularity."""
    if granularity == "hourly":
        return HOURLY_REQUIRED_FEATURES
    if granularity == "daily":
        return DAILY_REQUIRED_FEATURES
    raise ValueError(f"Unsupported granularity '{granularity}'. Expected 'hourly' or 'daily'.")


def validate_dataset(df: pd.DataFrame, granularity: Granularity) -> None:
    """Verify schema completeness, null-freeness, unique keys, and target integrity."""
    required_cols = set(get_required_features(granularity)) | set(IDENTIFIER_COLUMNS) | set(LEAKAGE_COLUMNS) | {TARGET_COLUMN}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset ({granularity}) is missing expected columns: {missing_cols}")

    if df.isnull().any().any():
        null_counts = df.isnull().sum()
        bad = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Dataset ({granularity}) contains unexpected null values: {bad}")

    key_cols = ["dteday", "hr"] if granularity == "hourly" else ["dteday"]
    dup_count = int(df.duplicated(subset=key_cols).sum())
    if dup_count > 0:
        raise ValueError(f"Dataset ({granularity}) contains {dup_count} duplicate keys on {key_cols}.")

    if not (df["casual"] + df["registered"] == df[TARGET_COLUMN]).all():
        raise ValueError(f"Dataset ({granularity}) failed integrity check: casual + registered != cnt.")


def load_dataset(granularity: Granularity, data_path: Path | None = None) -> pd.DataFrame:
    """Load, validate, and chronologically sort the bike rental dataset without modifying source files."""
    path = data_path or get_dataset_path(granularity)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    validate_dataset(df, granularity)

    sort_cols = ["dteday", "hr"] if granularity == "hourly" else ["dteday"]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    return df


def chronological_split(
    df: pd.DataFrame,
    granularity: Granularity,
    split_date: str = DEFAULT_SPLIT_DATE,
) -> ChronologicalSplit:
    """Split dataset chronologically into train (< split_date) and test (>= split_date).

    Leakage columns ('casual', 'registered') and row index ('instant') are excluded from X.
    'dteday' is retained in X so feature engineering can extract exact day-of-year before encoding.
    """
    required_features = list(get_required_features(granularity))
    feature_cols = ["dteday", *required_features] if "dteday" in df.columns else required_features

    dates = pd.to_datetime(df["dteday"])
    cutoff = pd.Timestamp(split_date)

    train_mask = dates < cutoff
    test_mask = dates >= cutoff

    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            f"Chronological split at '{split_date}' produced an empty partition "
            f"(train={int(train_mask.sum())}, test={int(test_mask.sum())})."
        )

    X_train = df.loc[train_mask, feature_cols].reset_index(drop=True)
    X_test = df.loc[test_mask, feature_cols].reset_index(drop=True)
    y_train = df.loc[train_mask, TARGET_COLUMN].astype(float).reset_index(drop=True)
    y_test = df.loc[test_mask, TARGET_COLUMN].astype(float).reset_index(drop=True)
    train_dates = df.loc[train_mask, "dteday"].reset_index(drop=True)
    test_dates = df.loc[test_mask, "dteday"].reset_index(drop=True)

    return ChronologicalSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_dates=train_dates,
        test_dates=test_dates,
    )
