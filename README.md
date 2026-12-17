# Bike Rental Demand Forecasting Using Machine Learning

An academic data science application that predicts **city-wide aggregate** bike rental demand at both **hourly** and **daily** levels using the UCI Capital Bikeshare dataset (**Washington D.C., 2011–2012**). It pairs a modular Python machine learning pipeline with a **FastAPI** backend and an interactive **Streamlit** + **Plotly** dashboard.

---

## 1. Project Overview & Scope

Bike-sharing operators need reliable demand forecasts to rebalance bicycles before peak commuter hours and plan daily fleet availability.

- **Dataset Coverage:** Capital Bikeshare telemetry in **Washington D.C.** from **`2011-01-01` to `2012-12-31`**.
- **City-Wide Aggregate Forecasting:** The models predict **total system-wide rental counts (`cnt`)**, **not station-level counts**, because the dataset does not include docking-station IDs or GPS coordinates.
- **Two Independent Models:**
  1. **Hourly Forecasting (`dataset/hour.csv`)**: `17,379` hourly records (`cnt` range `1` to `977`, mean `189.46`).
  2. **Daily Forecasting (`dataset/day.csv`)**: `731` daily records (`cnt` range `22` to `8,714`, mean `4,504.35`).

---

## 2. Data Quality & Anti-Leakage Rules

Original files in `dataset/` (`day.csv`, `hour.csv`, `Readme.txt`) are preserved unmodified.

- **Missing Values & Duplicates:** `0` explicit `NaN` values and `0` duplicate rows in both datasets.
- **No Target or Index Leakage:** `casual`, `registered` (which sum exactly to `cnt`), and sequential `instant` ID are dropped from all model inputs.
- **Chronological Train/Test Split:**
  - **Train:** `2011-01-01` to `2012-07-31` (~79.1%)
  - **Out-of-Time Test:** `2012-08-01` to `2012-12-31` (~20.9%)
- **Train-Only Imputation:** Sensor zero artifacts (`hum == 0` in 22 hourly rows; `windspeed == 0` in 2,180 hourly rows) are imputed using medians learned strictly on the training set.
- **Feature Engineering (`src/features.py`):** Replaces redundant `atemp` with `temp_atemp_diff = temp - atemp`, adds `temp_sq` and `temp_hum_interaction`, encodes cyclical `sin`/`cos` time features, and adds working-day commute indicators (`is_rush_hour`, `is_weekend_afternoon`).

---

## 3. Model Evaluation Results (`2012-08-01` to `2012-12-31` Test Set)

Seven regression algorithms were tuned using 4-fold `TimeSeriesSplit` cross-validation:

### Hourly Demand Forecasting (`3,632` test hours)

| Model | MAE | RMSE | $R^2$ | RMSLE |
| :--- | :---: | :---: | :---: | :---: |
| **Extra Trees Regressor (Best)** | **50.1214** | **74.8567** | **0.8849** | **0.3895** |
| XGBoost Regressor | 52.9639 | 74.9131 | 0.8847 | 0.5808 |
| Gradient Boosting Regressor | 55.1868 | 77.0285 | 0.8781 | 0.5482 |
| Random Forest Regressor | 55.7719 | 82.9512 | 0.8586 | 0.4134 |
| Decision Tree Regressor | 60.6211 | 90.5696 | 0.8315 | 0.4615 |
| Linear Regression | 82.7312 | 112.4780 | 0.7401 | 0.9543 |
| Ridge Regression | 83.4398 | 113.8942 | 0.7335 | 0.9531 |

### Daily Demand Forecasting (`153` test days)

| Model | MAE | RMSE | $R^2$ | RMSLE |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting Regressor (Best)** | **850.2302** | **990.7992** | **0.7139** | **0.4506** |
| Linear Regression | 798.5638 | 1043.8852 | 0.6824 | 0.4895 |
| Extra Trees Regressor | 1003.3144 | 1166.3576 | 0.6035 | 0.5000 |
| XGBoost Regressor | 979.1210 | 1196.3359 | 0.5829 | 0.4999 |
| Ridge Regression | 977.2423 | 1200.5520 | 0.5799 | 0.5049 |
| Random Forest Regressor | 1155.6408 | 1343.4232 | 0.4740 | 0.5282 |
| Decision Tree Regressor | 1128.8355 | 1415.6683 | 0.4159 | 0.5556 |

---

## 4. Dashboard Pages (`frontend/app.py`)

1. **Overview**: Dataset & model KPI cards, monthly registered vs. casual trend, and system scope summary.
2. **Data Explorer**: Filters for date range, season, weather, working day, and hour range, plus summary stats and CSV export.
3. **Demand & Weather Trends**: Hourly working-day vs. weekend profile, day-of-week breakdown, 14-day rolling daily trajectory, seasonal/weather boxplots, temperature/humidity scatter plots, and correlation heatmap.
4. **Demand Prediction**: User-friendly Hourly (+ 24-hour curve) and Daily predictors connected to FastAPI with CSV export.
5. **Model Comparison & Diagnostics**: MAE, RMSE, and $R^2$ charts, benchmark tables, Actual vs. Predicted scatter, residual distribution, and test prediction CSV export.
6. **Feature Importance**: Top engineered & encoded features for both models with CSV export.
7. **Project Information**: Clear summary of dataset coverage (Washington D.C., 2011–2012), methodology, and limitations.

---

## 5. Folder Structure

```text
Bike-Rental-Forecasting/
├── dataset/                # Read-only day.csv, hour.csv, Readme.txt
├── notebooks/              # EDA & modeling notebooks
├── src/                    # Data loading, feature engineering, training & evaluation
├── models/                 # Trained joblib pipelines, comparisons & metadata
├── backend/                # FastAPI REST backend (main.py, schemas.py, predictor.py)
├── frontend/               # Modular Streamlit + Plotly UI (app.py, api_client.py)
├── tests/                  # Automated pytest suite
├── reports/                # SIP report, PPTX deck, viva Q&A & figures
├── requirements.txt
└── run_project.bat
```

---

## 6. How to Run on Windows (One-Click Start & Stop)

### One-Click Start & Stop (Recommended)
1. **Double-click `run_project.bat`** to automatically:
   - Verify `.venv\Scripts\python.exe`, dependencies, and trained models.
   - Start the FastAPI backend (`8000`) and Streamlit dashboard (`8501`) in separate terminal windows (skipping any service already running).
   - Open the dashboard automatically in your browser.
2. **Double-click `STOP_PROJECT.bat`** when finished to safely stop only this project's backend and frontend servers without affecting any other Python processes.

- **Streamlit Dashboard URL:** `http://127.0.0.1:8501`
- **FastAPI API Documentation URL:** `http://127.0.0.1:8000/docs`

### Manual Launch (Optional)

Terminal 1 (FastAPI Backend):
```powershell
cd D:\Bike-Rental-Forecasting
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Streamlit Frontend):
```powershell
cd D:\Bike-Rental-Forecasting
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```

### Run Tests
```powershell
cd D:\Bike-Rental-Forecasting
.\.venv\Scripts\python.exe -m pytest -v
```
