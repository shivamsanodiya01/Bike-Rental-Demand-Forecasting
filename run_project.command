#!/bin/bash
cd "$(dirname "$0")"

echo "======================================"
echo " BIKE RENTAL DEMAND FORECASTING"
echo "======================================"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 is required."
    read -p "Press Enter to exit..."
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "[SETUP] Creating virtual environment..."
    python3 -m venv .venv || exit 1
fi

if ! .venv/bin/python -c "import fastapi,uvicorn,streamlit,plotly,pandas,numpy,sklearn,scipy,joblib,xgboost,matplotlib,seaborn,requests,httpx,pydantic" >/dev/null 2>&1; then
    echo "[SETUP] Installing dependencies..."
    .venv/bin/python -m pip install --upgrade pip || exit 1
    .venv/bin/python -m pip install -r requirements-portable.txt || exit 1
fi

if [ ! -f "models/hourly/best_model.joblib" ] || [ ! -f "models/daily/best_model.joblib" ]; then
    echo "ERROR: Trained models not found."
    read -p "Press Enter to exit..."
    exit 1
fi

echo "[START] Starting FastAPI..."
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

echo "[START] Starting Streamlit..."
.venv/bin/python -m streamlit run frontend/app.py --server.port 8501 --server.headless true &
UI_PID=$!

cleanup() {
    kill "$API_PID" "$UI_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "Waiting for dashboard..."
for i in {1..60}; do
    if curl -fsS http://127.0.0.1:8501 >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ! curl -fsS http://127.0.0.1:8501 >/dev/null 2>&1; then
    echo "Dashboard failed to start."
    exit 1
fi

echo "Opening dashboard..."
open http://127.0.0.1:8501

echo "Project is running. Press Ctrl+C to stop."
wait
