"""Train, tune, evaluate, and persist hourly and daily bike rental forecasting models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import DEFAULT_SPLIT_DATE, MODELS_DIR, PROJECT_ROOT, Granularity
from src.data_loader import chronological_split, load_dataset
from src.evaluation.metrics import clip_predictions, compute_regression_metrics
from src.evaluation.plots import generate_eda_figures, generate_evaluation_figures
from src.preprocessing import build_preprocessing_pipeline

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBRegressor = None
    XGBOOST_AVAILABLE = False

RANDOM_STATE = 42
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def _build_model_specs(granularity: Granularity) -> list[dict[str, Any]]:
    """Return candidate regressors and leak-free tuning grids."""
    n_splits = 4 if granularity == "hourly" else 4
    specs: list[dict[str, Any]] = [
        {
            "name": "Linear Regression",
            "estimator": LinearRegression(),
            "param_grid": {},
            "search": "none",
        },
        {
            "name": "Ridge Regression",
            "estimator": Ridge(random_state=RANDOM_STATE),
            "param_grid": {"regressor__alpha": [0.1, 1.0, 5.0, 15.0, 50.0]},
            "search": "grid",
        },
        {
            "name": "Decision Tree Regressor",
            "estimator": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "param_grid": {
                "regressor__max_depth": [6, 10, 14, 18],
                "regressor__min_samples_leaf": [2, 5, 10],
            },
            "search": "grid",
        },
        {
            "name": "Random Forest Regressor",
            "estimator": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "regressor__n_estimators": [150, 250],
                "regressor__max_depth": [12, 18, None],
                "regressor__min_samples_leaf": [1, 3, 5],
            },
            "search": "random",
            "n_iter": 6,
        },
        {
            "name": "Extra Trees Regressor",
            "estimator": ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "regressor__n_estimators": [150, 250],
                "regressor__max_depth": [12, 18, None],
                "regressor__min_samples_leaf": [1, 3, 5],
            },
            "search": "random",
            "n_iter": 6,
        },
        {
            "name": "Gradient Boosting Regressor",
            "estimator": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "param_grid": {
                "regressor__n_estimators": [150, 250],
                "regressor__learning_rate": [0.05, 0.08, 0.12],
                "regressor__max_depth": [3, 4, 5],
                "regressor__subsample": [0.85, 1.0],
            },
            "search": "random",
            "n_iter": 6,
        },
    ]

    if XGBOOST_AVAILABLE and XGBRegressor is not None:
        specs.append(
            {
                "name": "XGBoost Regressor",
                "estimator": XGBRegressor(
                    random_state=RANDOM_STATE,
                    objective="reg:squarederror",
                    n_jobs=-1,
                    verbosity=0,
                ),
                "param_grid": {
                    "regressor__n_estimators": [200, 350],
                    "regressor__learning_rate": [0.04, 0.07, 0.1],
                    "regressor__max_depth": [4, 5, 6],
                    "regressor__subsample": [0.85, 1.0],
                    "regressor__colsample_bytree": [0.85, 1.0],
                },
                "search": "random",
                "n_iter": 6,
            }
        )

    for s in specs:
        s["cv_splits"] = n_splits
    return specs


def _extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract normalized feature importances or absolute standardized coefficients."""
    ct = pipeline.named_steps["preprocessor"].named_steps["column_transformer"]
    feature_names = ct.get_feature_names_out().tolist()
    regressor = pipeline.named_steps["regressor"]

    if hasattr(regressor, "feature_importances_"):
        raw = np.asarray(regressor.feature_importances_, dtype=float)
    elif hasattr(regressor, "coef_"):
        raw = np.abs(np.asarray(regressor.coef_, dtype=float)).ravel()
    else:
        raw = np.zeros(len(feature_names), dtype=float)

    total = float(np.sum(raw))
    normalized = raw / total if total > 0 else raw

    fi_df = pd.DataFrame({"feature": feature_names, "importance": normalized})
    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    return fi_df


def train_and_evaluate_granularity(
    granularity: Granularity,
    split_date: str = DEFAULT_SPLIT_DATE,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> dict[str, Any]:
    """Train, tune, compare, and persist models for 'hourly' or 'daily' demand."""
    df = load_dataset(granularity)
    split = chronological_split(df, granularity=granularity, split_date=split_date)

    out_dir = models_dir / granularity
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = _build_model_specs(granularity)
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    test_preds_by_model: dict[str, np.ndarray] = {}

    for spec in specs:
        model_name = spec["name"]
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(granularity=granularity)),
                ("regressor", spec["estimator"]),
            ]
        )

        cv = TimeSeriesSplit(n_splits=spec["cv_splits"])
        search_mode = spec["search"]

        if search_mode == "grid":
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=spec["param_grid"],
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            search.fit(split.X_train, split.y_train)
            best_pipe = search.best_estimator_
            best_params = {k.replace("regressor__", ""): v for k, v in search.best_params_.items()}
            cv_rmse = float(-search.best_score_)
        elif search_mode == "random":
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=spec["param_grid"],
                n_iter=spec["n_iter"],
                cv=cv,
                scoring="neg_root_mean_squared_error",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            search.fit(split.X_train, split.y_train)
            best_pipe = search.best_estimator_
            best_params = {k.replace("regressor__", ""): v for k, v in search.best_params_.items()}
            cv_rmse = float(-search.best_score_)
        else:
            pipeline.fit(split.X_train, split.y_train)
            best_pipe = pipeline
            best_params = {}
            cv_rmse = None

        y_pred_test = clip_predictions(best_pipe.predict(split.X_test))
        metrics = compute_regression_metrics(split.y_test.to_numpy(), y_pred_test)

        row = {
            "model_name": model_name,
            "MAE": metrics["MAE"],
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
            "RMSLE": metrics["RMSLE"],
            "cv_RMSE": round(cv_rmse, 4) if cv_rmse is not None else None,
            "best_params": json.dumps(best_params),
        }
        results.append(row)
        fitted_models[model_name] = best_pipe
        test_preds_by_model[model_name] = y_pred_test

    comparison_df = pd.DataFrame(results).sort_values("RMSE", ascending=True).reset_index(drop=True)
    best_model_name = str(comparison_df.iloc[0]["model_name"])
    best_pipeline = fitted_models[best_model_name]
    best_preds = test_preds_by_model[best_model_name]

    # Save best pipeline
    best_model_path = out_dir / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)

    # Save comparison table
    comparison_path = out_dir / "comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    # Save test predictions for diagnostics & dashboard charts
    preds_df = pd.DataFrame(
        {
            "dteday": split.test_dates.values,
            "y_true": split.y_test.to_numpy(),
            "y_pred": np.round(best_preds, 2),
        }
    )
    if granularity == "hourly":
        preds_df["hr"] = split.X_test["hr"].to_numpy()
    preds_df["residual"] = np.round(preds_df["y_true"] - preds_df["y_pred"], 2)
    preds_path = out_dir / "test_predictions.csv"
    preds_df.to_csv(preds_path, index=False)

    # Save feature importance
    fi_df = _extract_feature_importance(best_pipeline)
    fi_path = out_dir / "feature_importance.csv"
    fi_df.to_csv(fi_path, index=False)

    # Generate real evaluation charts
    chart_paths = generate_evaluation_figures(
        granularity=granularity,
        comparison_df=comparison_df,
        predictions_df=preds_df,
        feature_importance_df=fi_df,
        figures_dir=figures_dir,
    )

    best_metrics = comparison_df.iloc[0].to_dict()
    metadata = {
        "granularity": granularity,
        "best_model_name": best_model_name,
        "best_params": json.loads(best_metrics["best_params"]),
        "metrics": {
            "MAE": best_metrics["MAE"],
            "MSE": best_metrics["MSE"],
            "RMSE": best_metrics["RMSE"],
            "R2": best_metrics["R2"],
            "RMSLE": best_metrics["RMSLE"],
        },
        "split_date": split_date,
        "train_rows": int(len(split.X_train)),
        "test_rows": int(len(split.X_test)),
        "train_date_range": [str(split.train_dates.iloc[0]), str(split.train_dates.iloc[-1])],
        "test_date_range": [str(split.test_dates.iloc[0]), str(split.test_dates.iloc[-1])],
        "xgboost_included": XGBOOST_AVAILABLE,
        "models_evaluated": comparison_df["model_name"].tolist(),
        "artifact_paths": {
            "model": str(best_model_path.relative_to(PROJECT_ROOT)),
            "comparison": str(comparison_path.relative_to(PROJECT_ROOT)),
            "feature_importance": str(fi_path.relative_to(PROJECT_ROOT)),
            "test_predictions": str(preds_path.relative_to(PROJECT_ROOT)),
            "figures": [str(Path(p).relative_to(PROJECT_ROOT)) for p in chart_paths],
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def run_all_training() -> dict[str, Any]:
    """Generate EDA charts and train/evaluate both hourly and daily forecasting systems."""
    hour_df = load_dataset("hourly")
    day_df = load_dataset("daily")
    eda_charts = generate_eda_figures(hour_df, day_df, REPORTS_FIGURES_DIR)

    hourly_meta = train_and_evaluate_granularity("hourly")
    daily_meta = train_and_evaluate_granularity("daily")

    summary = {
        "eda_figures": [str(Path(p).relative_to(PROJECT_ROOT)) for p in eda_charts],
        "hourly": hourly_meta,
        "daily": daily_meta,
    }
    (MODELS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_all_training()
    print(json.dumps(summary, indent=2))
