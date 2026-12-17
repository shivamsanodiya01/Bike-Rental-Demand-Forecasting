"""Generate EDA, model comparison, residual, actual-vs-predicted, and feature importance charts."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")


def generate_eda_figures(hour_df: pd.DataFrame, day_df: pd.DataFrame, figures_dir: Path) -> list[str]:
    """Create and save exploratory data analysis charts from the real datasets."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Hourly demand profile: workingday vs non-workingday
    fig, ax = plt.subplots(figsize=(10, 5))
    hourly_grp = hour_df.groupby(["hr", "workingday"])["cnt"].mean().reset_index()
    hourly_grp["Day Type"] = hourly_grp["workingday"].map({0: "Weekend / Holiday", 1: "Working Day"})
    sns.lineplot(data=hourly_grp, x="hr", y="cnt", hue="Day Type", marker="o", linewidth=2.3, ax=ax)
    ax.set_title("Average Hourly Bike Rentals: Working Day vs Weekend/Holiday", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hour of Day (0 - 23)")
    ax.set_ylabel("Mean Rental Count (cnt)")
    ax.set_xticks(range(0, 24))
    fig.tight_layout()
    p1 = figures_dir / "eda_hourly_profile.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Seasonal & Weather impact on daily demand
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    season_map = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
    weather_map = {1: "Clear", 2: "Mist/Cloudy", 3: "Light Rain/Snow", 4: "Severe"}
    day_plot = day_df.copy()
    day_plot["Season"] = day_plot["season"].map(season_map)
    day_plot["Weather"] = day_plot["weathersit"].map(weather_map)

    sns.boxplot(data=day_plot, x="Season", y="cnt", order=["Spring", "Summer", "Fall", "Winter"], ax=axes[0])
    axes[0].set_title("Daily Demand by Season", fontweight="bold")
    axes[0].set_ylabel("Daily Rentals (cnt)")

    sns.boxplot(data=day_plot, x="Weather", y="cnt", order=["Clear", "Mist/Cloudy", "Light Rain/Snow"], ax=axes[1])
    axes[1].set_title("Daily Demand by Weather Condition", fontweight="bold")
    axes[1].set_ylabel("Daily Rentals (cnt)")

    fig.tight_layout()
    p2 = figures_dir / "eda_season_weather.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Correlation heatmap (hourly numerical features)
    fig, ax = plt.subplots(figsize=(10, 8))
    corr_cols = ["temp", "atemp", "hum", "windspeed", "hr", "mnth", "yr", "workingday", "weathersit", "cnt"]
    corr = hour_df[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Feature Correlation Matrix (hour.csv)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p3 = figures_dir / "eda_correlation_heatmap.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def generate_evaluation_figures(
    granularity: str,
    comparison_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    feature_importance_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Generate model comparison, actual vs predicted, residual, and feature importance plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    title_prefix = granularity.capitalize()

    # 1. Model comparison bar charts (RMSE & R2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    comp_sorted = comparison_df.sort_values("RMSE", ascending=True)
    sns.barplot(data=comp_sorted, y="model_name", x="RMSE", palette="viridis", hue="model_name", legend=False, ax=axes[0])
    axes[0].set_title(f"{title_prefix} Models - Test RMSE (Lower is Better)", fontweight="bold")
    axes[0].set_xlabel("RMSE")
    axes[0].set_ylabel("")

    comp_r2 = comparison_df.sort_values("R2", ascending=False)
    sns.barplot(data=comp_r2, y="model_name", x="R2", palette="crest", hue="model_name", legend=False, ax=axes[1])
    axes[1].set_title(f"{title_prefix} Models - Test R2 (Higher is Better)", fontweight="bold")
    axes[1].set_xlabel("R2 Score")
    axes[1].set_ylabel("")

    fig.tight_layout()
    p1 = figures_dir / f"{granularity}_model_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Actual vs Predicted (scatter + chronological time window)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y_true = predictions_df["y_true"].to_numpy()
    y_pred = predictions_df["y_pred"].to_numpy()
    max_val = float(max(np.max(y_true), np.max(y_pred)))

    axes[0].scatter(y_true, y_pred, alpha=0.45, s=18, color="#2563eb", edgecolors="none")
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Perfect Prediction")
    axes[0].set_title(f"{title_prefix} Best Model: Actual vs Predicted", fontweight="bold")
    axes[0].set_xlabel("Actual Rental Count (cnt)")
    axes[0].set_ylabel("Predicted Rental Count")
    axes[0].legend()

    slice_len = min(168, len(predictions_df))
    tail_df = predictions_df.iloc[:slice_len]
    axes[1].plot(range(slice_len), tail_df["y_true"], label="Actual", linewidth=1.8, color="#0f172a")
    axes[1].plot(range(slice_len), tail_df["y_pred"], label="Predicted", linewidth=1.6, linestyle="--", color="#0284c7")
    axes[1].set_title(f"{title_prefix} Test Horizon Preview (First {slice_len} Records)", fontweight="bold")
    axes[1].set_xlabel("Chronological Test Index")
    axes[1].set_ylabel("Rental Count")
    axes[1].legend()

    fig.tight_layout()
    p2 = figures_dir / f"{granularity}_actual_vs_predicted.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Residual diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    residuals = predictions_df["residual"].to_numpy()
    axes[0].scatter(y_pred, residuals, alpha=0.4, s=16, color="#7c3aed", edgecolors="none")
    axes[0].axhline(0.0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"{title_prefix} Residuals vs Predicted", fontweight="bold")
    axes[0].set_xlabel("Predicted Rental Count")
    axes[0].set_ylabel("Residual (Actual - Predicted)")

    sns.histplot(residuals, bins=35, kde=True, color="#0d9488", ax=axes[1])
    axes[1].axvline(0.0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"{title_prefix} Residual Distribution", fontweight="bold")
    axes[1].set_xlabel("Residual")

    fig.tight_layout()
    p3 = figures_dir / f"{granularity}_residuals.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Top 15 Feature Importances
    if not feature_importance_df.empty:
        top_fi = feature_importance_df.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top_fi["feature"], top_fi["importance"], color="#1d4ed8")
        ax.set_title(f"{title_prefix} Top 15 Feature Importances", fontweight="bold")
        ax.set_xlabel("Normalized Importance")
        fig.tight_layout()
        p4 = figures_dir / f"{granularity}_feature_importance.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved.append(str(p4))

    return saved
