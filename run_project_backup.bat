@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Bike Rental Demand Forecasting - One-Click Launcher

set "NO_BROWSER=0"
if /I "%~1"=="--no-browser" set "NO_BROWSER=1"

set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"
set "API_URL=http://127.0.0.1:8000/health"
set "UI_URL=http://127.0.0.1:8501"

echo ====================================================================
echo   Bike Rental Demand Forecasting - One-Click Project Launcher
echo   Location: %~dp0
echo ====================================================================
echo.

REM 1. Check virtual environment
if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment not found at:
    echo         "%VENV_PYTHON%"
    echo.
    echo To set up the environment, run:
    echo   python -m venv .venv --system-site-packages
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    if "%NO_BROWSER%"=="0" pause
    exit /b 1
)
echo [OK] Found virtual environment: .venv\Scripts\python.exe

REM 2. Verify required Python packages
"%VENV_PYTHON%" -c "import fastapi, uvicorn, streamlit, plotly, pandas, sklearn, joblib, requests" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] One or more required Python packages are missing in .venv.
    echo Please run:
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    if "%NO_BROWSER%"=="0" pause
    exit /b 1
)
echo [OK] Required dependencies verified.

REM 3. Verify trained model artifacts exist
if not exist "%~dp0models\hourly\best_model.joblib" (
    echo [ERROR] Trained hourly model not found: models\hourly\best_model.joblib
    echo Run: .venv\Scripts\python.exe -m src.training.train_models
    if "%NO_BROWSER%"=="0" pause
    exit /b 1
)
if not exist "%~dp0models\daily\best_model.joblib" (
    echo [ERROR] Trained daily model not found: models\daily\best_model.joblib
    echo Run: .venv\Scripts\python.exe -m src.training.train_models
    if "%NO_BROWSER%"=="0" pause
    exit /b 1
)
echo [OK] Trained hourly and daily models found.
echo.

REM 4. Check FastAPI backend on port 8000
"%VENV_PYTHON%" -c "import socket, sys; s=socket.socket(); s.settimeout(0.5); r=s.connect_ex(('127.0.0.1', 8000)); s.close(); sys.exit(0 if r==0 else 1)" >nul 2>&1
if not errorlevel 1 (
    "%VENV_PYTHON%" -c "import urllib.request, sys; r=urllib.request.urlopen('%API_URL%', timeout=2); sys.exit(0 if r.status==200 else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Port 8000 is already in use by another application ^(not FastAPI^).
        echo Please free port 8000 or run STOP_PROJECT.bat and retry.
        if "%NO_BROWSER%"=="0" pause
        exit /b 1
    )
    echo [SKIP] FastAPI backend is already running on port 8000.
) else (
    echo [START] Launching FastAPI backend on port 8000...
    start "Bike Rental Forecasting - FastAPI Backend" /D "%~dp0" cmd /k ""%VENV_PYTHON%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
)

REM Wait for FastAPI /health readiness (up to 30 seconds)
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 60;$i++){ try{ if((Invoke-WebRequest -UseBasicParsing -Uri '%API_URL%' -TimeoutSec 2).StatusCode -eq 200){ $ok=$true; break } }catch{}; Start-Sleep -Milliseconds 500 }; if(-not $ok){ exit 1 }"
if errorlevel 1 (
    echo [ERROR] FastAPI backend did not respond on %API_URL% within 30 seconds.
    echo Check the FastAPI terminal window for error logs.
    if "%NO_BROWSER%"=="0" pause
    exit /b 1
)
echo [READY] FastAPI backend is healthy at http://127.0.0.1:8000

REM 5. Check Streamlit frontend on port 8501
"%VENV_PYTHON%" -c "import socket, sys; s=socket.socket(); s.settimeout(0.5); r=s.connect_ex(('127.0.0.1', 8501)); s.close(); sys.exit(0 if r==0 else 1)" >nul 2>&1
if not errorlevel 1 (
    "%VENV_PYTHON%" -c "import urllib.request, sys; r=urllib.request.urlopen('%UI_URL%', timeout=2); sys.exit(0 if r.status==200 else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Port 8501 is already in use by another application ^(not Streamlit^).
        echo Please free port 8501 or run STOP_PROJECT.bat and retry.
        if "%NO_BROWSER%"=="0" pause
        exit /b 1
    )
    echo [SKIP] Streamlit frontend is already running on port 8501.
) else (
    echo [START] Launching Streamlit dashboard on port 8501...
    start "Bike Rental Forecasting - Streamlit Dashboard" /D "%~dp0" cmd /k ""%VENV_PYTHON%" -m streamlit run frontend/app.py --server.port 8501 --server.headless true"
)

REM Wait for Streamlit HTTP 200 readiness (up to 30 seconds)
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 60;$i++){ try{ if((Invoke-WebRequest -UseBasicParsing -Uri '%UI_URL%' -TimeoutSec 2).StatusCode -eq 200){ $ok=$true; break } }catch{}; Start-Sleep -Milliseconds 500 }; if(-not $ok){ exit 1 }"
if errorlevel 1 (
    echo [ERROR] Streamlit dashboard did not respond on %UI_URL% within 30 seconds.
    echo Check the Streamlit terminal window for error logs.
    if "%NO_BROWSER%"=="0" pause
    exit /b 1
)
echo [READY] Streamlit dashboard is running at http://127.0.0.1:8501
echo.
echo ====================================================================
echo   STARTUP COMPLETE
echo   - Dashboard URL : http://127.0.0.1:8501
echo   - FastAPI Docs  : http://127.0.0.1:8000/docs
echo   - Stop Servers  : Double-click STOP_PROJECT.bat
echo ====================================================================
echo.

if "%NO_BROWSER%"=="0" (
    start "" "http://127.0.0.1:8501"
    pause
)
exit /b 0
