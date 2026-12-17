"""Reusable scikit-learn preprocessing pipelines for hourly and daily bike rental forecasting."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DEFAULT_SPLIT_DATE,
    HOUR_CATEGORIES,
    MODELS_DIR,
    SEASON_CATEGORIES,
    WEATHERSIT_CATEGORIES,
    WEEKDAY_CATEGORIES,
    Granularity,
)
from src.data_loader import chronological_split, load_dataset
from src.features import BikeFeatureEngineer, get_engineered_feature_groups


def _get_categorical_domains(granularity: Granularity) -> list[list[int]]:
    """Return fixed category domains aligned with categorical columns."""
    domains = [SEASON_CATEGORIES, WEATHERSIT_CATEGORIES, WEEKDAY_CATEGORIES]
    if granularity == "hourly":
        domains.append(HOUR_CATEGORIES)
    return domains


def build_preprocessing_pipeline(
    granularity: Granularity,
    impute_zero_windspeed: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Create an end-to-end preprocessing Pipeline from raw input DataFrame to model-ready matrix."""
    numeric_cols, categorical_cols, binary_cols = get_engineered_feature_groups(granularity)
    categorical_domains = _get_categorical_domains(granularity)

    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=categorical_domains,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    binary_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
            ("bin", binary_transformer, binary_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                BikeFeatureEngineer(
                    granularity=granularity,
                    impute_zero_windspeed=impute_zero_windspeed,
                ),
            ),
            ("column_transformer", column_transformer),
        ]
    )


def save_preprocessor(pipeline: Pipeline, path: Path) -> Path:
    """Persist a fitted preprocessing Pipeline with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_preprocessor(path: Path) -> Pipeline:
    """Load a persisted preprocessing Pipeline from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Preprocessor artifact not found: {path}")
    return joblib.load(path)


def run_phase1_preprocessing(
    split_date: str = DEFAULT_SPLIT_DATE,
    models_dir: Path = MODELS_DIR,
) -> dict[str, dict[str, object]]:
    """Run Phase 1 loading, splitting, fitting, and saving preprocessors for hourly & daily data."""
    models_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, object]] = {}

    for granularity in ("hourly", "daily"):
        df = load_dataset(granularity)
        split = chronological_split(df, granularity=granularity, split_date=split_date)

        preprocessor = build_preprocessing_pipeline(granularity=granularity)
        X_train_transformed = preprocessor.fit_transform(split.X_train)
        X_test_transformed = preprocessor.transform(split.X_test)

        artifact_path = save_preprocessor(
            preprocessor,
            models_dir / f"{granularity}_preprocessor.joblib",
        )
        fe: BikeFeatureEngineer = preprocessor.named_steps["feature_engineering"]
        feature_names = preprocessor.named_steps["column_transformer"].get_feature_names_out().tolist()

        summary[granularity] = {
            "total_rows": int(len(df)),
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "train_date_range": [str(split.train_dates.iloc[0]), str(split.train_dates.iloc[-1])],
            "test_date_range": [str(split.test_dates.iloc[0]), str(split.test_dates.iloc[-1])],
            "raw_input_columns": list(split.X_train.columns),
            "engineered_feature_count": int(len(fe.get_feature_names_out())),
            "encoded_feature_count": int(X_train_transformed.shape[1]),
            "encoded_feature_names": feature_names,
            "train_transformed_shape": list(X_train_transformed.shape),
            "test_transformed_shape": list(X_test_transformed.shape),
            "learned_hum_median": round(fe.hum_median_, 6),
            "learned_windspeed_median": round(fe.windspeed_median_, 6),
            "artifact_path": str(artifact_path.relative_to(models_dir.parent)),
        }

    summary_path = models_dir / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_phase1_preprocessing()
    print(json.dumps(report, indent=2))
