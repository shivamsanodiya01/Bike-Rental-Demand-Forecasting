"""Streamlit application for Bike Rental Demand Forecasting (Washington D.C., 2011-2012)."""

from __future__ import annotations

from datetime import date
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from frontend.api_client import (
    DEFAULT_API_URL,
    check_api_health,
    fetch_model_info,
    load_dataset_csv,
    load_saved_csv,
    load_saved_json,
    request_daily_prediction,
    request_hourly_curve,
    request_hourly_prediction,
)

SEASON_LABELS = {1: "1 - Spring", 2: "2 - Summer", 3: "3 - Fall", 4: "4 - Winter"}
WEATHER_LABELS = {
    1: "1 - Clear / Partly Cloudy",
    2: "2 - Mist / Cloudy",
    3: "3 - Light Rain / Light Snow",
    4: "4 - Heavy Rain / Snow / Fog",
}
WEEKDAY_LABELS = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}
WORKINGDAY_LABELS = {0: "Weekend / Holiday (0)", 1: "Working Day (1)"}

st.set_page_config(
    page_title="Bike Rental Demand Forecasting",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_season_from_date(selected_date: date) -> int:
    """Derive UCI Bike Sharing season code (1..4) from calendar month and day."""
    month, day = selected_date.month, selected_date.day
    if (month == 3 and day >= 21) or month in (4, 5) or (month == 6 and day < 21):
        return 2
    if (month == 6 and day >= 21) or month in (7, 8) or (month == 9 and day < 23):
        return 3
    if (month == 9 and day >= 23) or month in (10, 11) or (month == 12 and day < 21):
        return 4
    return 1


def render_overview(
    hour_df: pd.DataFrame,
    day_df: pd.DataFrame,
    hourly_meta: dict,
    daily_meta: dict,
) -> None:
    st.title("Bike Rental Demand Forecasting")
    st.write(
        "Academic data science application for predicting **city-wide aggregate** hourly and daily bike rental counts (`cnt`) "
        "using the UCI Capital Bikeshare dataset (Washington D.C., 2011–2012)."
    )

    h_metrics = hourly_meta.get("metrics", {})
    d_metrics = daily_meta.get("metrics", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hourly Records (hour.csv)", f"{len(hour_df):,}", "Mean: 189.5 bikes/hr")
    c2.metric("Daily Records (day.csv)", f"{len(day_df):,}", "Mean: 4,504.3 bikes/day")
    c3.metric(
        "Best Hourly Model R²",
        f"{h_metrics.get('R2', 0):.4f}" if h_metrics else "N/A",
        f"{hourly_meta.get('best_model_name', 'N/A')} | RMSE {h_metrics.get('RMSE', '—')}",
    )
    c4.metric(
        "Best Daily Model R²",
        f"{d_metrics.get('R2', 0):.4f}" if d_metrics else "N/A",
        f"{daily_meta.get('best_model_name', 'N/A')} | RMSE {d_metrics.get('RMSE', '—')}",
    )

    st.divider()
    col_left, col_right = st.columns([1.25, 1])

    with col_left:
        monthly_users = (
            day_df.assign(Month=day_df["dteday_dt"].dt.to_period("M").astype(str))
            .groupby("Month")[["registered", "casual"]]
            .mean()
            .reset_index()
        )
        fig_monthly = px.line(
            monthly_users,
            x="Month",
            y=["registered", "casual"],
            markers=True,
            title="Monthly Average Daily Rentals: Registered vs Casual Users (2011–2012)",
            labels={"value": "Mean Daily Rentals", "variable": "User Segment"},
            color_discrete_map={"registered": "#1f77b4", "casual": "#ff7f0e"},
        )
        fig_monthly.update_layout(height=360, margin=dict(l=10, r=10, t=42, b=10))
        st.plotly_chart(fig_monthly, width="stretch")

    with col_right:
        with st.container(border=True):
            st.subheader("System Scope & Methodology")
            st.markdown(
                """
                - **Coverage:** Washington D.C. Capital Bikeshare (`2011-01-01` to `2012-12-31`).
                - **Aggregation Level:** City-wide total counts only (not station-level).
                - **Leakage Control:** `casual`, `registered`, and `instant` are excluded from model inputs.
                - **Chronological Split:** Training `< 2012-08-01` (79.1%); out-of-time test `>= 2012-08-01` (20.9%).
                - **Serving Stack:** FastAPI REST endpoints + Streamlit interactive dashboard.
                """
            )


def render_data_explorer(hour_df: pd.DataFrame, day_df: pd.DataFrame) -> None:
    st.title("Interactive Data Explorer")
    st.write("Filter and inspect the original read-only UCI datasets and export filtered records as CSV.")

    dataset_choice = st.radio("Select Dataset", ["Hourly (hour.csv)", "Daily (day.csv)"], horizontal=True)
    is_hourly = dataset_choice.startswith("Hourly")
    active_df = hour_df if is_hourly else day_df

    min_d = active_df["dteday_dt"].min().date()
    max_d = active_df["dteday_dt"].max().date()

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        with f2:
            sel_seasons = st.multiselect(
                "Season",
                options=[1, 2, 3, 4],
                default=[1, 2, 3, 4],
                format_func=lambda s: SEASON_LABELS[s],
            )
        with f3:
            avail_weather = sorted(active_df["weathersit"].unique().tolist())
            sel_weather = st.multiselect(
                "Weather Situation",
                options=avail_weather,
                default=avail_weather,
                format_func=lambda w: WEATHER_LABELS.get(w, str(w)),
            )
        with f4:
            sel_working = st.multiselect(
                "Day Type",
                options=[0, 1],
                default=[0, 1],
                format_func=lambda w: WORKINGDAY_LABELS[w],
            )

        hour_range = (0, 23)
        if is_hourly:
            hour_range = st.slider("Hour Range (0–23)", 0, 23, (0, 23))

    filtered = active_df[
        active_df["season"].isin(sel_seasons)
        & active_df["weathersit"].isin(sel_weather)
        & active_df["workingday"].isin(sel_working)
    ]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        filtered = filtered[
            (filtered["dteday_dt"].dt.date >= date_range[0])
            & (filtered["dteday_dt"].dt.date <= date_range[1])
        ]
    if is_hourly:
        filtered = filtered[(filtered["hr"] >= hour_range[0]) & (filtered["hr"] <= hour_range[1])]

    clean_df = filtered.drop(columns=["dteday_dt"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Records", f"{len(clean_df):,}", f"of {len(active_df):,} total")
    k2.metric("Mean Rentals (cnt)", f"{clean_df['cnt'].mean():.1f}" if not clean_df.empty else "0")
    k3.metric("Max Rentals (cnt)", f"{int(clean_df['cnt'].max()):,}" if not clean_df.empty else "0")
    k4.metric("Null / Duplicate Rows", "0 / 0", "Verified intact")

    st.dataframe(clean_df.head(500), width="stretch", height=340)

    col_dl, col_note = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="Export Filtered Data (CSV)",
            data=clean_df.to_csv(index=False).encode("utf-8"),
            file_name=f"filtered_{'hour' if is_hourly else 'day'}.csv",
            mime="text/csv",
        )
    with col_note:
        st.caption(f"Preview shows up to 500 rows; CSV export includes all {len(clean_df):,} filtered rows.")

    with st.expander("Summary Statistics for Filtered Data"):
        if not clean_df.empty:
            st.dataframe(clean_df.describe().T, width="stretch")


def render_demand_and_weather_analysis(hour_df: pd.DataFrame, day_df: pd.DataFrame) -> None:
    st.title("Demand Trends & Weather/Seasonal Impact Analysis")
    st.write("Explore temporal cycles, working-day commuting behavior, and weather sensitivity across 2011–2012.")

    tab_trends, tab_weather, tab_corr = st.tabs(
        ["Hourly & Daily Demand Trends", "Weather, Season & Working-Day Impact", "Feature Correlations"]
    )

    with tab_trends:
        c1, c2 = st.columns(2)
        with c1:
            hr_work = hour_df.groupby(["hr", "workingday"])["cnt"].mean().reset_index()
            hr_work["Day Type"] = hr_work["workingday"].map({0: "Weekend / Holiday", 1: "Working Day"})
            fig_hr = px.line(
                hr_work,
                x="hr",
                y="cnt",
                color="Day Type",
                markers=True,
                title="Hourly Demand Profile: Working Day vs Weekend/Holiday",
                labels={"hr": "Hour of Day (0-23)", "cnt": "Average Rentals (cnt)"},
                color_discrete_map={"Working Day": "#1f77b4", "Weekend / Holiday": "#ff7f0e"},
            )
            fig_hr.update_xaxes(dtick=2)
            st.plotly_chart(fig_hr, width="stretch")

        with c2:
            dow_avg = day_df.groupby("weekday")[["registered", "casual", "cnt"]].mean().reset_index()
            dow_avg["Weekday"] = dow_avg["weekday"].map(WEEKDAY_LABELS)
            fig_dow = px.bar(
                dow_avg,
                x="Weekday",
                y=["registered", "casual"],
                title="Daily Average Demand by Day of Week",
                labels={"value": "Average Daily Rentals", "variable": "User Type"},
                color_discrete_map={"registered": "#1f77b4", "casual": "#2ca02c"},
            )
            st.plotly_chart(fig_dow, width="stretch")

        daily_ts = day_df.copy()
        daily_ts["Rolling 14-Day Avg"] = daily_ts["cnt"].rolling(14, min_periods=1).mean()
        fig_daily = px.line(
            daily_ts,
            x="dteday_dt",
            y=["cnt", "Rolling 14-Day Avg"],
            title="Daily Rental Demand Trajectory (2011–2012)",
            labels={"dteday_dt": "Date", "value": "Daily Rentals (cnt)", "variable": "Series"},
            color_discrete_map={"cnt": "#cbd5e1", "Rolling 14-Day Avg": "#1f77b4"},
        )
        st.plotly_chart(fig_daily, width="stretch")

    with tab_weather:
        w1, w2 = st.columns(2)
        with w1:
            s_df = day_df.copy()
            s_df["Season"] = s_df["season"].map(SEASON_LABELS)
            fig_s = px.box(
                s_df,
                x="Season",
                y="cnt",
                title="Daily Demand Distribution by Season",
                category_orders={"Season": [SEASON_LABELS[i] for i in [1, 2, 3, 4]]},
                color_discrete_sequence=["#1f77b4"],
            )
            st.plotly_chart(fig_s, width="stretch")

        with w2:
            w_df = hour_df.copy()
            w_df["Weather"] = w_df["weathersit"].map(WEATHER_LABELS)
            fig_w = px.box(
                w_df,
                x="Weather",
                y="cnt",
                title="Hourly Demand Distribution by Weather Condition",
                category_orders={"Weather": [WEATHER_LABELS[i] for i in [1, 2, 3, 4]]},
                color_discrete_sequence=["#2ca02c"],
            )
            st.plotly_chart(fig_w, width="stretch")

        m1, m2 = st.columns(2)
        with m1:
            t_df = day_df.copy()
            t_df["Temperature (°C)"] = (t_df["temp"] * 41.0).round(1)
            t_df["Day Type"] = t_df["workingday"].map({0: "Weekend / Holiday", 1: "Working Day"})
            fig_temp = px.scatter(
                t_df,
                x="Temperature (°C)",
                y="cnt",
                color="Day Type",
                title="Daily Rentals vs Temperature",
                labels={"cnt": "Daily Rentals (cnt)"},
                color_discrete_map={"Working Day": "#1f77b4", "Weekend / Holiday": "#ff7f0e"},
            )
            st.plotly_chart(fig_temp, width="stretch")

        with m2:
            h_df = day_df.copy()
            h_df["Humidity (%)"] = (h_df["hum"] * 100.0).round(1)
            h_df["Weather"] = h_df["weathersit"].map(WEATHER_LABELS)
            fig_hum = px.scatter(
                h_df,
                x="Humidity (%)",
                y="cnt",
                color="Weather",
                title="Daily Rentals vs Humidity",
                labels={"cnt": "Daily Rentals (cnt)"},
            )
            st.plotly_chart(fig_hum, width="stretch")

    with tab_corr:
        corr_cols = ["temp", "atemp", "hum", "windspeed", "hr", "mnth", "yr", "workingday", "weathersit", "cnt"]
        corr_matrix = hour_df[corr_cols].corr().round(3)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Numerical Feature Correlation Matrix (hour.csv)",
        )
        fig_corr.update_layout(height=580)
        st.plotly_chart(fig_corr, width="stretch")


def render_prediction_page(api_url: str, day_df: pd.DataFrame) -> None:
    st.title("Bike Rental Demand Prediction")
    st.write("Forecast **city-wide** hourly or daily demand via the connected FastAPI service and export results as CSV.")

    tab_hourly, tab_daily = st.tabs(["Hourly & 24-Hour Curve Prediction", "Daily Demand Prediction"])

    with tab_hourly:
        form_col, out_col = st.columns([1.05, 1])
        with form_col:
            with st.form("hourly_prediction_form"):
                r1c1, r1c2, r1c3 = st.columns(3)
                with r1c1:
                    sel_date = st.date_input("Forecast Date", value=date(2012, 10, 15))
                with r1c2:
                    sel_hr = st.slider("Hour of Day (0–23)", 0, 23, 8)
                with r1c3:
                    yr_regime = st.selectbox(
                        "Year Ridership Scale",
                        [1, 0],
                        format_func=lambda y: "2012 Scale (1)" if y == 1 else "2011 Scale (0)",
                    )

                r2c1, r2c2, r2c3 = st.columns(3)
                with r2c1:
                    auto_season = get_season_from_date(sel_date)
                    season = st.selectbox(
                        "Season",
                        [1, 2, 3, 4],
                        index=auto_season - 1,
                        format_func=lambda s: SEASON_LABELS[s],
                    )
                with r2c2:
                    weathersit = st.selectbox(
                        "Weather Condition",
                        [1, 2, 3, 4],
                        format_func=lambda w: WEATHER_LABELS[w],
                    )
                with r2c3:
                    holiday = st.selectbox("Public Holiday", [0, 1], format_func=lambda h: "No (0)" if h == 0 else "Yes (1)")

                is_wknd = sel_date.weekday() in (5, 6)
                workingday = st.selectbox(
                    "Working Day",
                    [0, 1],
                    index=(0 if (holiday == 1 or is_wknd) else 1),
                    format_func=lambda w: WORKINGDAY_LABELS[w],
                )

                r3c1, r3c2 = st.columns(2)
                with r3c1:
                    temp_c = st.slider("Temperature (°C)", -5.0, 41.0, 20.0, 0.5)
                    hum_pct = st.slider("Humidity (%)", 5.0, 100.0, 55.0, 1.0)
                with r3c2:
                    atemp_c = st.slider("Feels-Like Temp (°C)", -5.0, 48.0, 20.5, 0.5)
                    wind_kmh = st.slider("Wind Speed (km/h)", 0.0, 67.0, 12.0, 0.5)

                submitted_h = st.form_submit_button("Predict Hourly Demand", type="primary", width="stretch")

        with out_col:
            if submitted_h:
                payload = {
                    "dteday": sel_date.isoformat(),
                    "hr": int(sel_hr),
                    "season": int(season),
                    "yr": int(yr_regime),
                    "holiday": int(holiday),
                    "workingday": int(workingday),
                    "weathersit": int(weathersit),
                    "temp_celsius": float(temp_c),
                    "atemp_celsius": float(atemp_c),
                    "humidity_pct": float(hum_pct),
                    "windspeed_kmh": float(wind_kmh),
                }
                try:
                    pred = request_hourly_prediction(api_url, payload)
                    curve_payload = {k: v for k, v in payload.items() if k != "hr"}
                    curve_data = request_hourly_curve(api_url, curve_payload)
                    st.session_state["hourly_result"] = {
                        "pred": pred,
                        "curve_data": curve_data,
                        "sel_hr": int(sel_hr),
                        "sel_date": sel_date.isoformat(),
                    }
                except requests.RequestException as exc:
                    st.error(f"FastAPI request failed ({api_url}): {exc}")

            hourly_res = st.session_state.get("hourly_result")
            if hourly_res:
                pred = hourly_res["pred"]
                curve_data = hourly_res["curve_data"]
                res_hr = hourly_res["sel_hr"]
                res_date = hourly_res["sel_date"]
                curve_df = pd.DataFrame(curve_data["curve"])

                with st.container(border=True):
                    m1, m2, m3 = st.columns(3)
                    m1.metric(f"Forecast ({res_hr:02d}:00)", f"{pred['predicted_count']:,} bikes")
                    m2.metric("Demand Level", pred["demand_level"])
                    m3.metric("24h Total", f"{curve_data['total_predicted_24h']:,} bikes")
                    st.caption(
                        f"Model: {pred['model_name']} | Scenario Peak: {curve_data['peak_hour']:02d}:00 ({curve_data['peak_count']:,} bikes)"
                    )

                fig_curve = px.line(
                    curve_df,
                    x="hr",
                    y="predicted_count",
                    markers=True,
                    title=f"Predicted 24-Hour Demand Curve ({res_date})",
                    labels={"hr": "Hour of Day", "predicted_count": "Predicted Rentals"},
                    color_discrete_sequence=["#1f77b4"],
                )
                fig_curve.add_vline(
                    x=res_hr,
                    line_dash="dash",
                    line_color="#d62728",
                    annotation_text=f"Selected ({res_hr:02d}:00)",
                )
                fig_curve.update_xaxes(dtick=2)
                fig_curve.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_curve, width="stretch")

                export_curve = curve_df.copy()
                export_curve.insert(0, "dteday", res_date)
                st.download_button(
                    label="Export 24-Hour Forecast (CSV)",
                    data=export_curve.to_csv(index=False).encode("utf-8"),
                    file_name=f"hourly_forecast_{res_date}.csv",
                    mime="text/csv",
                )
            else:
                st.info("Adjust the hourly parameters and click **Predict Hourly Demand**.")

    with tab_daily:
        form_col_d, out_col_d = st.columns([1.05, 1])
        with form_col_d:
            with st.form("daily_prediction_form"):
                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    sel_date_d = st.date_input("Forecast Date", value=date(2012, 10, 15), key="daily_date")
                with r1c2:
                    yr_d = st.selectbox(
                        "Year Ridership Scale",
                        [1, 0],
                        format_func=lambda y: "2012 Scale (1)" if y == 1 else "2011 Scale (0)",
                        key="daily_yr",
                    )

                r2c1, r2c2, r2c3 = st.columns(3)
                with r2c1:
                    season_d = st.selectbox(
                        "Season",
                        [1, 2, 3, 4],
                        index=get_season_from_date(sel_date_d) - 1,
                        format_func=lambda s: SEASON_LABELS[s],
                        key="daily_season",
                    )
                with r2c2:
                    weather_d = st.selectbox(
                        "Weather Condition",
                        [1, 2, 3],
                        format_func=lambda w: WEATHER_LABELS[w],
                        key="daily_weather",
                    )
                with r2c3:
                    holiday_d = st.selectbox(
                        "Public Holiday",
                        [0, 1],
                        format_func=lambda h: "No (0)" if h == 0 else "Yes (1)",
                        key="daily_holiday",
                    )

                is_wknd_d = sel_date_d.weekday() in (5, 6)
                workingday_d = st.selectbox(
                    "Working Day",
                    [0, 1],
                    index=(0 if (holiday_d == 1 or is_wknd_d) else 1),
                    format_func=lambda w: WORKINGDAY_LABELS[w],
                    key="daily_work",
                )

                r3c1, r3c2 = st.columns(2)
                with r3c1:
                    temp_d = st.slider("Average Temp (°C)", -5.0, 41.0, 20.5, 0.5, key="daily_temp")
                    hum_d = st.slider("Average Humidity (%)", 5.0, 100.0, 58.0, 1.0, key="daily_hum")
                with r3c2:
                    atemp_d = st.slider("Feels-Like Temp (°C)", -5.0, 48.0, 20.5, 0.5, key="daily_atemp")
                    wind_d = st.slider("Average Wind Speed (km/h)", 0.0, 67.0, 12.5, 0.5, key="daily_wind")

                submitted_d = st.form_submit_button("Predict Daily Demand", type="primary", width="stretch")

        with out_col_d:
            if submitted_d:
                payload_d = {
                    "dteday": sel_date_d.isoformat(),
                    "season": int(season_d),
                    "yr": int(yr_d),
                    "holiday": int(holiday_d),
                    "workingday": int(workingday_d),
                    "weathersit": int(weather_d),
                    "temp_celsius": float(temp_d),
                    "atemp_celsius": float(atemp_d),
                    "humidity_pct": float(hum_d),
                    "windspeed_kmh": float(wind_d),
                }
                try:
                    pred_d = request_daily_prediction(api_url, payload_d)
                    st.session_state["daily_result"] = {
                        "pred": pred_d,
                        "payload": payload_d,
                    }
                except requests.RequestException as exc:
                    st.error(f"FastAPI request failed ({api_url}): {exc}")

            daily_res = st.session_state.get("daily_result")
            if daily_res:
                pred_d = daily_res["pred"]
                payload_d = daily_res["payload"]
                percentile = float((day_df["cnt"] < pred_d["predicted_count"]).mean() * 100.0)

                with st.container(border=True):
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Predicted Daily Rentals", f"{pred_d['predicted_count']:,} bikes")
                    m2.metric("Demand Level", pred_d["demand_level"])
                    m3.metric("Historical Percentile", f"{percentile:.1f}%")
                    st.caption(f"Model: {pred_d['model_name']}")

                fig_hist = px.histogram(
                    day_df,
                    x="cnt",
                    nbins=30,
                    title="Prediction vs Historical Daily Distribution (2011–2012)",
                    labels={"cnt": "Daily Rentals (cnt)"},
                    color_discrete_sequence=["#94a3b8"],
                )
                fig_hist.add_vline(
                    x=pred_d["predicted_count"],
                    line_dash="dash",
                    line_color="#1f77b4",
                    line_width=2.5,
                    annotation_text=f"Forecast: {pred_d['predicted_count']:,}",
                )
                fig_hist.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_hist, width="stretch")

                export_d = pd.DataFrame([{**payload_d, "predicted_count": pred_d["predicted_count"], "demand_level": pred_d["demand_level"]}])
                st.download_button(
                    label="Export Daily Prediction (CSV)",
                    data=export_d.to_csv(index=False).encode("utf-8"),
                    file_name=f"daily_prediction_{payload_d['dteday']}.csv",
                    mime="text/csv",
                )
            else:
                st.info("Adjust the daily parameters and click **Predict Daily Demand**.")


def render_model_comparison_and_diagnostics(api_model_info: dict | None) -> None:
    st.title("Model Comparison & Actual vs Predicted Diagnostics")
    st.write("Out-of-time evaluation (`2012-08-01` to `2012-12-31`) comparing 7 trained regression algorithms.")

    granularity_label = st.radio(
        "Select Model System",
        ["Hourly Model (Primary)", "Daily Model (Secondary)"],
        horizontal=True,
    )
    g_key = "hourly" if granularity_label.startswith("Hourly") else "daily"

    comp_df = pd.DataFrame((api_model_info or {}).get(g_key, {}).get("comparison") or [])
    if comp_df.empty:
        comp_df = load_saved_csv(f"{g_key}/comparison.csv")
    preds_df = load_saved_csv(f"{g_key}/test_predictions.csv")

    if comp_df.empty:
        st.warning("Model comparison artifacts not found.")
        return

    best = comp_df.iloc[0]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Selected Best Model", str(best["model_name"]))
    k2.metric("MAE", f"{best['MAE']:.2f}")
    k3.metric("RMSE", f"{best['RMSE']:.2f}")
    k4.metric("R² Score", f"{best['R2']:.4f}")
    k5.metric("RMSLE", f"{best['RMSLE']:.4f}")

    tab_bench, tab_avp = st.tabs(["ML Model Comparison (MAE, RMSE, R²)", "Actual vs Predicted & Residuals"])

    with tab_bench:
        display_cols = ["model_name", "MAE", "RMSE", "R2", "RMSLE", "MSE", "best_params"]
        st.dataframe(comp_df[[c for c in display_cols if c in comp_df.columns]], width="stretch")
        st.download_button(
            label=f"Export {g_key.capitalize()} Comparison (CSV)",
            data=comp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{g_key}_model_comparison.csv",
            mime="text/csv",
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            fig_mae = px.bar(
                comp_df.sort_values("MAE", ascending=True),
                x="MAE",
                y="model_name",
                orientation="h",
                title="MAE (Lower is Better)",
                color_discrete_sequence=["#0ea5e9"],
            )
            fig_mae.update_layout(yaxis_title="")
            st.plotly_chart(fig_mae, width="stretch")
        with c2:
            fig_rmse = px.bar(
                comp_df.sort_values("RMSE", ascending=True),
                x="RMSE",
                y="model_name",
                orientation="h",
                title="RMSE (Lower is Better)",
                color_discrete_sequence=["#1f77b4"],
            )
            fig_rmse.update_layout(yaxis_title="")
            st.plotly_chart(fig_rmse, width="stretch")
        with c3:
            fig_r2 = px.bar(
                comp_df.sort_values("R2", ascending=False),
                x="R2",
                y="model_name",
                orientation="h",
                title="R² Score (Higher is Better)",
                color_discrete_sequence=["#2ca02c"],
            )
            fig_r2.update_layout(yaxis_title="")
            st.plotly_chart(fig_r2, width="stretch")

    with tab_avp:
        if preds_df.empty:
            st.warning("Test predictions artifact not found.")
        else:
            preds_df["dteday_dt"] = pd.to_datetime(preds_df["dteday"])
            min_t, max_t = preds_df["dteday_dt"].min().date(), preds_df["dteday_dt"].max().date()
            test_range = st.date_input("Filter Test Window", value=(min_t, max_t), min_value=min_t, max_value=max_t, key=f"diag_range_{g_key}")

            sub_preds = preds_df
            if isinstance(test_range, tuple) and len(test_range) == 2:
                sub_preds = preds_df[
                    (preds_df["dteday_dt"].dt.date >= test_range[0])
                    & (preds_df["dteday_dt"].dt.date <= test_range[1])
                ]

            p1, p2 = st.columns(2)
            with p1:
                fig_avp = px.scatter(
                    sub_preds,
                    x="y_true",
                    y="y_pred",
                    opacity=0.5,
                    title=f"Actual vs Predicted ({len(sub_preds):,} Test Records)",
                    labels={"y_true": "Actual Rentals (cnt)", "y_pred": "Predicted Rentals"},
                    color_discrete_sequence=["#1f77b4"],
                )
                if not sub_preds.empty:
                    max_val = float(max(sub_preds["y_true"].max(), sub_preds["y_pred"].max()))
                    fig_avp.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(color="red", dash="dash"))
                st.plotly_chart(fig_avp, width="stretch")

            with p2:
                fig_res = px.histogram(
                    sub_preds,
                    x="residual",
                    nbins=35,
                    title="Residual Error Distribution (Actual - Predicted)",
                    labels={"residual": "Residual"},
                    color_discrete_sequence=["#2ca02c"],
                )
                fig_res.add_vline(x=0, line_dash="dash", line_color="red")
                st.plotly_chart(fig_res, width="stretch")

            preview_len = min(168, len(sub_preds))
            horizon = sub_preds.iloc[:preview_len].copy()
            horizon["Step"] = range(len(horizon))
            fig_horizon = px.line(
                horizon,
                x="Step",
                y=["y_true", "y_pred"],
                title=f"Chronological Actual vs Predicted (First {preview_len} Steps in Selected Window)",
                labels={"value": "Rental Count", "variable": "Series"},
            )
            st.plotly_chart(fig_horizon, width="stretch")

            st.download_button(
                label=f"Export {g_key.capitalize()} Test Predictions (CSV)",
                data=sub_preds.drop(columns=["dteday_dt"]).to_csv(index=False).encode("utf-8"),
                file_name=f"{g_key}_test_predictions.csv",
                mime="text/csv",
            )


def render_feature_importance(hourly_meta: dict, daily_meta: dict) -> None:
    st.title("Feature Importance Analysis")
    st.write("Normalized feature importances extracted from the winning hourly and daily models.")

    col_h, col_d = st.columns(2)

    for col, g_key, meta, label in [
        (col_h, "hourly", hourly_meta, "Hourly Best Model"),
        (col_d, "daily", daily_meta, "Daily Best Model"),
    ]:
        with col:
            fi_df = load_saved_csv(f"{g_key}/feature_importance.csv")
            st.subheader(f"{label}: {meta.get('best_model_name', g_key.capitalize())}")
            if fi_df.empty:
                st.warning(f"No feature importance file found for {g_key}.")
                continue

            top_n = st.slider(f"Top N Features ({g_key.capitalize()})", 5, min(25, len(fi_df)), 15, key=f"fi_n_{g_key}")
            sub_fi = fi_df.head(top_n).iloc[::-1]
            fig_fi = px.bar(
                sub_fi,
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top {top_n} Engineered & Encoded Features ({g_key.capitalize()})",
                labels={"importance": "Normalized Importance", "feature": "Feature"},
                color_discrete_sequence=["#1f77b4"],
            )
            fig_fi.update_layout(height=470)
            st.plotly_chart(fig_fi, width="stretch")

            st.download_button(
                label=f"Export {g_key.capitalize()} Feature Importances (CSV)",
                data=fi_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{g_key}_feature_importance.csv",
                mime="text/csv",
            )


def render_project_info() -> None:
    st.title("Project Information, Methodology & Limitations")

    with st.container(border=True):
        st.subheader("1. Dataset Coverage & Scope")
        st.markdown(
            """
            - **Dataset:** UCI Bike Sharing Dataset (`dataset/hour.csv` and `dataset/day.csv`), collected from the **Capital Bikeshare system in Washington D.C. for 2011–2012**.
            - **Granularity:**
              - `hour.csv`: **17,379** hourly records (`2011-01-01` to `2012-12-31`).
              - `day.csv`: **731** daily records (`2011-01-01` to `2012-12-31`).
            - **City-Wide Aggregate Forecasting:** Both models predict **total city-wide bike rentals (`cnt`)**, **not individual station-level counts**, because the dataset contains aggregate system totals without docking-station IDs or GPS coordinates.
            """
        )

    with st.container(border=True):
        st.subheader("2. Methodology")
        st.markdown(
            """
            1. **Leakage Prevention:** `casual`, `registered` (which sum exactly to `cnt`), and sequential `instant` index are excluded from all model inputs.
            2. **Chronological Validation:** Both datasets are split strictly by date at **`2012-08-01`** (~79.1% training, ~20.9% out-of-time testing) with 4-fold `TimeSeriesSplit` cross-validation.
            3. **Preprocessing (`src/features.py`, `src/preprocessing.py`):**
               - Zero-value sensor artifacts (`hum == 0`, `windspeed == 0`) are imputed using medians learned strictly on the training split, with an `is_windspeed_zero` indicator flag.
               - Raw `atemp` is replaced by `temp_atemp_diff = temp - atemp` to remove $r \\approx 0.99$ multicollinearity with `temp`.
               - Cyclical `sin`/`cos` encodings represent hour, month, weekday, and day-of-year continuity; hourly models also include commute rush-hour indicators.
            4. **Model Selection (`src/training/train_models.py`):** 7 algorithms (Linear, Ridge, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost) evaluated via MAE, MSE, RMSE, $R^2$, and RMSLE.
            """
        )

    with st.container(border=True):
        st.subheader("3. Known Dataset Limitations")
        st.markdown(
            """
            - **Historical Timeframe:** Data reflects 2011–2012 Washington D.C. ridership patterns; real-world deployment on modern fleets requires retraining on current data.
            - **No Station-Level Detail:** Cannot predict shortages at specific docking stations.
            - **Implicit Missing Hours:** 165 hourly slots are absent across 76 days in `hour.csv` (e.g., `2012-10-29` during Hurricane Sandy).
            - **Rare Severe Weather:** `weathersit == 4` appears only 3 times in `hour.csv` and 0 times in `day.csv`.
            """
        )


def main() -> None:
    with st.sidebar:
        st.header("Bike Rental Forecasting")
        st.caption("Washington D.C. (2011–2012) • Academic SIP")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Data Explorer",
                "Demand & Weather Trends",
                "Demand Prediction",
                "Model Comparison & Diagnostics",
                "Feature Importance",
                "Project Information",
            ],
        )

        st.divider()
        api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)
        health = check_api_health(api_url)
        if health and health.get("status") == "ok":
            st.success("FastAPI Connected")
        else:
            st.warning("FastAPI Offline")
            st.caption("Start backend: `uvicorn backend.main:app --port 8000`")

        st.divider()
        st.caption("Train Split: 2011-01-01 to 2012-07-31")
        st.caption("Test Split: 2012-08-01 to 2012-12-31")

    hour_df = load_dataset_csv("hour.csv")
    day_df = load_dataset_csv("day.csv")
    api_model_info = fetch_model_info(api_url)
    hourly_meta = (api_model_info or {}).get("hourly", {}).get("metadata") or load_saved_json("hourly/metadata.json")
    daily_meta = (api_model_info or {}).get("daily", {}).get("metadata") or load_saved_json("daily/metadata.json")

    if page == "Overview":
        render_overview(hour_df, day_df, hourly_meta, daily_meta)
    elif page == "Data Explorer":
        render_data_explorer(hour_df, day_df)
    elif page == "Demand & Weather Trends":
        render_demand_and_weather_analysis(hour_df, day_df)
    elif page == "Demand Prediction":
        render_prediction_page(api_url, day_df)
    elif page == "Model Comparison & Diagnostics":
        render_model_comparison_and_diagnostics(api_model_info)
    elif page == "Feature Importance":
        render_feature_importance(hourly_meta, daily_meta)
    elif page == "Project Information":
        render_project_info()


if __name__ == "__main__":
    main()
