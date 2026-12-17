"""Generate a clean 12-slide PowerPoint presentation (.pptx) with real metrics and figures."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(29, 78, 216)
SLATE = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)
LIGHT_BG = RGBColor(241, 245, 249)


def _add_header(slide, title_text: str, subtitle_text: str = "") -> None:
    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if subtitle_text:
        p2 = tf.add_paragraph()
        p2.text = subtitle_text
        p2.font.size = Pt(13)
        p2.font.color.rgb = SLATE


def _add_bullets(slide, bullets: list[str], left=0.7, top=1.4, width=11.8, height=5.5, font_size=16) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = NAVY
        p.space_after = Pt(10)


def _add_table(slide, df: pd.DataFrame, left=0.6, top=1.5, width=12.1, height=4.6) -> None:
    rows, cols = len(df) + 1, len(df.columns)
    table_shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table

    for j, col_name in enumerate(df.columns):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        p = cell.text_frame.paragraphs[0]
        p.text = str(col_name)
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = WHITE

    for i, row in df.iterrows():
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            if i % 2 == 1:
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT_BG
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(11)
            p.font.color.rgb = NAVY


def build_sip_presentation() -> Path:
    """Create reports/Bike_Rental_SIP_Presentation.pptx from real artifacts."""
    hourly_meta = json.loads((MODELS_DIR / "hourly" / "metadata.json").read_text(encoding="utf-8"))
    daily_meta = json.loads((MODELS_DIR / "daily" / "metadata.json").read_text(encoding="utf-8"))
    hourly_comp = pd.read_csv(MODELS_DIR / "hourly" / "comparison.csv")
    daily_comp = pd.read_csv(MODELS_DIR / "daily" / "comparison.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY
    tb = s1.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Bike Rental Demand Forecasting Using Machine Learning"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.LEFT
    p2 = tf.add_paragraph()
    p2.text = "\nCollege Summer Internship Project (SIP) | Dual-Granularity Hourly & Daily Forecasting\nFastAPI REST Service + Interactive Streamlit Analytics Platform"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(191, 219, 254)

    # Slide 2: Problem Statement & Objectives
    s2 = prs.slides.add_slide(blank_layout)
    _add_header(s2, "Problem Statement & Project Objectives", "Addressing urban bike-sharing fleet rebalancing through ML")
    _add_bullets(s2, [
        "Challenge: Bike-sharing stations experience severe shortages during commuter peaks and surpluses in off-peak or rainy hours.",
        "Goal: Accurately forecast both hourly (short-term rebalancing) and daily (capacity planning) rental counts (cnt).",
        "Constraint 1: Prevent data leakage by strictly excluding casual, registered, and sequential instant index.",
        "Constraint 2: Validate chronologically (train on 2011-01-01 to 2012-07-31; test on 2012-08-01 to 2012-12-31).",
        "Deliverable: End-to-end ML pipelines served via FastAPI and visualized in a 9-page Streamlit dashboard.",
    ])

    # Slide 3: Dataset Overview & Quality Audit
    s3 = prs.slides.add_slide(blank_layout)
    _add_header(s3, "Dataset Overview & Quality Audit", "Capital Bikeshare System (Washington D.C., 2011–2012)")
    _add_bullets(s3, [
        "hour.csv: 17,379 hourly records × 17 columns (cnt range: 1 to 977, mean: 189.46, median: 142).",
        "day.csv: 731 daily records × 16 columns (cnt range: 22 to 8,714, mean: 4,504.35, median: 4,548).",
        "Zero explicit NaN values and zero duplicate keys across both datasets; exact identity casual + registered = cnt.",
        "Key anomalies discovered: 165 missing hourly slots across 76 days (e.g., Hurricane Sandy on 2012-10-29).",
        "Zero-sensor artifacts: hum == 0 (22 hourly rows) and windspeed == 0 (2,180 hourly rows) handled via train-only median imputation.",
        "Severe multicollinearity: temp vs atemp Pearson correlation is 0.9917 (daily) and 0.9877 (hourly).",
    ])

    # Slide 4: Exploratory Data Analysis
    s4 = prs.slides.add_slide(blank_layout)
    _add_header(s4, "Exploratory Data Analysis", "Commuter bimodality and seasonal/weather sensitivity")
    if (FIGURES_DIR / "eda_hourly_profile.png").exists():
        s4.shapes.add_picture(str(FIGURES_DIR / "eda_hourly_profile.png"), Inches(0.5), Inches(1.4), width=Inches(6.1))
    if (FIGURES_DIR / "eda_season_weather.png").exists():
        s4.shapes.add_picture(str(FIGURES_DIR / "eda_season_weather.png"), Inches(6.7), Inches(1.4), width=Inches(6.2))

    # Slide 5: Feature Engineering & Preprocessing
    s5 = prs.slides.add_slide(blank_layout)
    _add_header(s5, "Leak-Free Feature Engineering Pipeline", "Custom scikit-learn BikeFeatureEngineer + ColumnTransformer")
    _add_bullets(s5, [
        "Leakage Removal: Explicitly drops casual, registered, cnt, and instant before any transformation.",
        "Train-Only Imputation: Learns non-zero medians (hum=0.62, windspeed=0.194 hourly) strictly on training rows.",
        "Multicollinearity Reduction: Replaces redundant atemp with temp_atemp_diff = temp - atemp and adds temp_sq, temp_hum_interaction.",
        "Cyclical Encodings: Sine/Cosine transforms for hour (24h), month (12m), weekday (7d), and day-of-year (365.25d).",
        "Domain Indicators: is_rush_hour, is_working_commute_morning/evening, is_weekend_afternoon, is_adverse_weather.",
        "Output Matrix: 63 encoded features for hourly forecasting; 33 encoded features for daily forecasting.",
    ])

    # Slide 6: System Architecture
    s6 = prs.slides.add_slide(blank_layout)
    _add_header(s6, "End-to-End System Architecture", "Modular Python ML Core + FastAPI Backend + Streamlit Dashboard")
    _add_bullets(s6, [
        "Data & Feature Layer (src/): data_loader.py, features.py, preprocessing.py ensure identical transforms in training and serving.",
        "Training & Evaluation Layer (src/training/, src/evaluation/): TimeSeriesSplit (4-fold CV) tuning across 7 algorithms.",
        "Model Registry (models/hourly/, models/daily/): Stores serialized joblib pipelines, comparison CSVs, and metadata JSON.",
        "Backend REST API (backend/main.py): FastAPI serving GET /health, GET /model-info, POST /predict/hourly, POST /predict/daily, and POST /predict/hourly/curve.",
        "Frontend Analytics UI (frontend/app.py): 9-page commercial Streamlit dashboard with Plotly visuals and CSV export.",
    ])

    # Slide 7: Hourly Model Comparison
    s7 = prs.slides.add_slide(blank_layout)
    _add_header(s7, "Hourly Forecasting Benchmark (hour.csv)", f"Winner: {hourly_meta['best_model_name']} | Test R² = {hourly_meta['metrics']['R2']}")
    h_table = hourly_comp[["model_name", "MAE", "RMSE", "R2", "RMSLE"]].copy()
    _add_table(s7, h_table, left=0.5, top=1.45, width=6.1, height=4.4)
    if (FIGURES_DIR / "hourly_model_comparison.png").exists():
        s7.shapes.add_picture(str(FIGURES_DIR / "hourly_model_comparison.png"), Inches(6.75), Inches(1.45), width=Inches(6.2))

    # Slide 8: Daily Model Comparison
    s8 = prs.slides.add_slide(blank_layout)
    _add_header(s8, "Daily Forecasting Benchmark (day.csv)", f"Winner: {daily_meta['best_model_name']} | Test R² = {daily_meta['metrics']['R2']}")
    d_table = daily_comp[["model_name", "MAE", "RMSE", "R2", "RMSLE"]].copy()
    _add_table(s8, d_table, left=0.5, top=1.45, width=6.1, height=4.4)
    if (FIGURES_DIR / "daily_model_comparison.png").exists():
        s8.shapes.add_picture(str(FIGURES_DIR / "daily_model_comparison.png"), Inches(6.75), Inches(1.45), width=Inches(6.2))

    # Slide 9: Actual vs Predicted & Residuals
    s9 = prs.slides.add_slide(blank_layout)
    _add_header(s9, "Diagnostics: Actual vs Predicted & Residuals", "Out-of-time test evaluation (2012-08-01 to 2012-12-31)")
    if (FIGURES_DIR / "hourly_actual_vs_predicted.png").exists():
        s9.shapes.add_picture(str(FIGURES_DIR / "hourly_actual_vs_predicted.png"), Inches(0.5), Inches(1.35), width=Inches(6.1))
    if (FIGURES_DIR / "hourly_residuals.png").exists():
        s9.shapes.add_picture(str(FIGURES_DIR / "hourly_residuals.png"), Inches(6.7), Inches(1.35), width=Inches(6.1))

    # Slide 10: Feature Importance Insights
    s10 = prs.slides.add_slide(blank_layout)
    _add_header(s10, "Key Demand Drivers (Feature Importance)", "Domain commute flags and temperature lead model decisions")
    if (FIGURES_DIR / "hourly_feature_importance.png").exists():
        s10.shapes.add_picture(str(FIGURES_DIR / "hourly_feature_importance.png"), Inches(0.5), Inches(1.4), width=Inches(6.0))
    if (FIGURES_DIR / "daily_feature_importance.png").exists():
        s10.shapes.add_picture(str(FIGURES_DIR / "daily_feature_importance.png"), Inches(6.7), Inches(1.4), width=Inches(6.0))

    # Slide 11: Application & Testing Highlights
    s11 = prs.slides.add_slide(blank_layout)
    _add_header(s11, "Live Application & Automated Testing", "Verified end-to-end via pytest, FastAPI TestClient, and Streamlit")
    _add_bullets(s11, [
        "FastAPI Service: Validated with Pydantic v2 schemas (physical units °C, %, km/h normalized internally).",
        "Streamlit Dashboard: 9 pages including Live Hourly/Daily Predictors, 24-Hour Curve Simulator, and CSV Downloads.",
        "Automated Testing: Full pytest suite verifying data integrity, zero temporal leakage, model serialization, and all REST endpoints.",
        "Reproducibility: Single-command Windows launcher (run_project.bat) and pinned requirements.txt.",
    ])

    # Slide 12: Limitations & Future Scope
    s12 = prs.slides.add_slide(blank_layout)
    _add_header(s12, "Limitations, Future Scope & Conclusion", "Summary of project outcomes and next steps")
    _add_bullets(s12, [
        "Limitations: Historical dataset covers 2011–2012 Washington D.C. only; city-wide counts without station-level GPS coordinates; extreme weather class 4 has only 3 hourly samples.",
        "Future Scope: Incorporate real-time weather APIs, station-level spatial graph models, holiday/event calendars, and drift monitoring.",
        f"Conclusion: Extra Trees achieved R² = {hourly_meta['metrics']['R2']} (RMSE {hourly_meta['metrics']['RMSE']}) for hourly demand, and Gradient Boosting achieved R² = {daily_meta['metrics']['R2']} (RMSE {daily_meta['metrics']['RMSE']}) for daily demand under strict out-of-time evaluation.",
    ])

    out_path = REPORTS_DIR / "Bike_Rental_SIP_Presentation.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    return out_path


if __name__ == "__main__":
    p = build_sip_presentation()
    print(f"Saved presentation to: {p}")
