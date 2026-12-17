# Simple Project Explanation (For a 2nd-Year B.Tech Student)

If someone asks you **"Explain your Bike Rental Demand Forecasting project in simple words"**, here is the clearest way to understand and explain every piece from start to finish.

---

## 1. What Problem Are We Solving?
Imagine you manage a city bike-sharing company (like Yulu or Capital Bikeshare).
- At **8:30 AM on a Monday**, office commuters rush out of metro stations and need bikes immediately.
- At **2:00 PM on a sunny Sunday**, tourists rent bikes in parks.
- On a **rainy winter morning**, almost nobody rides.

If you don't know how many bikes people will rent in the next hour or tomorrow, stations either run empty or sit full. Our project uses **Machine Learning** to predict how many bikes will be rented (`cnt`) given the **date, hour, season, holiday/working day, temperature, humidity, and wind speed**.

---

## 2. What Data Did We Use?
We used two real CSV files from Washington D.C.'s Capital Bikeshare system (`2011` and `2012`):
- **`hour.csv`** (`17,379` rows): One row per hour. Used for our **Primary Hourly Model**.
- **`day.csv`** (`731` rows): One row per day. Used for our **Secondary Daily Model**.

Inside the CSVs, there are two columns called `casual` (walk-in riders) and `registered` (subscribers), and `casual + registered = cnt`.
- **Important rule**: We **delete `casual` and `registered`** from our inputs! Why? Because in real life, if you are predicting how many total bikes will be rented tomorrow, you obviously don't already know how many casual or registered riders showed up tomorrow. Leaving them in would be cheating (**data leakage**).
- We also drop `instant` (just the row serial number `1, 2, 3...`).

---

## 3. How Did We Clean & Prepare the Data?
1. **Checked for errors**: No missing `NaN` cells or duplicate rows, *but* we noticed `hum = 0` (22 hours) and `windspeed = 0` (2,180 hours), which are faulty/calm sensor readings, plus `temp` and `atemp` (feels-like temp) are 99% identical.
2. **Chronological Split (Time-Aware)**: Instead of shuffling rows randomly, we trained on **Jan 2011 – July 2012 (~79%)** and tested on **Aug 2012 – Dec 2012 (~21%)**. Just like in real life, the model learns from the past to predict the future!
3. **Smart Feature Engineering (`src/features.py`)**:
   - **Cyclical Encoding (sin/cos)**: Hour `23` (11 PM) and hour `0` (midnight) are right next to each other on a clock! Converting `hr`, `mnth`, and `weekday` into `sin` and `cos` helps the math understand that clocks and calendars loop around.
   - **Commute Flags**: We created `is_rush_hour` (7–9 AM & 5–7 PM on working days) and `is_weekend_afternoon`. This single feature became the #1 clue for the hourly model!
   - **Thermal Difference**: Instead of keeping two 99%-identical temperature columns, we kept `temp` and `temp - atemp`.

---

## 4. How Did We Train & Pick the Best Models?
We wrapped all cleaning + encoding steps inside a **Scikit-learn Pipeline** so there are zero mismatches between training and live prediction. Then we trained **7 different ML algorithms** (Linear Regression, Ridge, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, and XGBoost) and tuned them using `TimeSeriesSplit`.

**Real Winners:**
- **Hourly Model Winner**: **Extra Trees Regressor** $\rightarrow$ **$R^2 = 0.8849$** (explains ~88.5% of hourly demand variation, average error $\text{MAE} \approx 50$ bikes/hour).
- **Daily Model Winner**: **Gradient Boosting Regressor** $\rightarrow$ **$R^2 = 0.7139$** (average error $\text{MAE} \approx 850$ bikes/day).

---

## 5. How Does the Full Software App Work?
Think of the software in **3 layers**:
1. **Saved Brains (`models/`)**: Our trained pipelines are saved as `.joblib` files so they don't need to retrain every time.
2. **FastAPI Backend (`backend/main.py`)**: A fast Python web server that loads the `.joblib` models and listens for requests like `POST /predict/hourly` or `POST /predict/daily`. It checks that inputs make sense (e.g., hour must be `0..23`) using Pydantic.
3. **Streamlit Dashboard (`frontend/app.py`)**: A sleek 9-page web dashboard where users explore charts, move sliders for temperature/weather/hour, click **Predict**, see a **24-hour forecast curve**, compare all 7 models, and download results as CSV.

---

## 6. One-Sentence Elevator Pitch for Your Presentation
> *"We built a leak-free, dual-granularity machine learning system that predicts hourly ($R^2 = 0.885$) and daily ($R^2 = 0.714$) city bike rentals using chronological validation, served through a FastAPI microservice and a 9-page interactive Streamlit analytics dashboard."*
