@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Bike Rental Demand Forecasting - One-Click Launcher

set "NO_BROWSER=0"
if /I "%~1"=="--no-browser" set "NO_BROWSER=1"

set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"
set "API_URL=http://127.0.0.1:8000/health"
set "UI_URL=http://127.0.0.1:8501"

echo ============================================================
echo   BIKE RENTAL DEMAND FORECASTING
echo   Automatic Setup and Launcher
echo ============================================================
echo.

REM 1. Check Python 3.13
py -3.13 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.13 is required.
    echo Install Python 3.13 and try again.
    goto :FAIL
)

REM 2. Create virtual environment if missing
if not exist "%VENV_PYTHON%" (
    echo [SETUP] Creating virtual environment...
    py -3.13 -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo [ERROR] Virtual environment creation failed.
        goto :FAIL
    )
)

echo [OK] Virtual environment ready.

REM 3. Install dependencies if missing
"%VENV_PYTHON%" -c "import fastapi,uvicorn,streamlit,plotly,pandas,numpy,sklearn,scipy,joblib,xgboost,matplotlib,seaborn,requests,httpx,pydantic" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Installing project dependencies...
    "%VENV_PYTHON%" -m pip install --upgrade pip
    if errorlevel 1 goto :FAIL

    "%VENV_PYTHON%" -m pip install -r "%~dp0requirements-portable.txt"
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        goto :FAIL
    )
)

echo [OK] Dependencies verified.

REM 4. Verify datasets
if not exist "%~dp0dataset\day.csv" (
    echo [ERROR] dataset\day.csv not found.
    goto :FAIL
)
if not exist "%~dp0dataset\hour.csv" (
    echo [ERROR] dataset\hour.csv not found.
    goto :FAIL
)

REM 5. Verify trained models
if not exist "%~dp0models\hourly\best_model.joblib" (
    echo [ERROR] Hourly model missing.
    goto :FAIL
)
if not exist "%~dp0models\daily\best_model.joblib" (
    echo [ERROR] Daily model missing.
    goto :FAIL
)

echo [OK] Datasets and trained models found.
echo.

REM 6. Check backend port
"%VENV_PYTHON%" -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); r=s.connect_ex(('127.0.0.1',8000)); s.close(); sys.exit(0 if r==0 else 1)" >nul 2>&1
if not errorlevel 1 (
    "%VENV_PYTHON%" -c "import urllib.request,sys; r=urllib.request.urlopen('%API_URL%',timeout=2); sys.exit(0 if r.status==200 else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Port 8000 is occupied by another application.
        goto :FAIL
    )
    echo [SKIP] Backend already running.
) else (
    echo [START] Starting FastAPI...
    start "Bike Rental - Backend" /D "%~dp0" cmd /k ""%VENV_PYTHON%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
)

REM 7. Wait for backend
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 60;$i++){try{if((Invoke-WebRequest -UseBasicParsing -Uri '%API_URL%' -TimeoutSec 2).StatusCode -eq 200){$ok=$true;break}}catch{};Start-Sleep -Milliseconds 500};if(-not $ok){exit 1}"
if errorlevel 1 (
    echo [ERROR] Backend did not become ready.
    goto :FAIL
)

echo [READY] Backend running.

REM 8. Check frontend port
"%VENV_PYTHON%" -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); r=s.connect_ex(('127.0.0.1',8501)); s.close(); sys.exit(0 if r==0 else 1)" >nul 2>&1
if not errorlevel 1 (
    "%VENV_PYTHON%" -c "import urllib.request,sys; r=urllib.request.urlopen('%UI_URL%',timeout=2); sys.exit(0 if r.status==200 else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Port 8501 is occupied by another application.
        goto :FAIL
    )
    echo [SKIP] Dashboard already running.
) else (
    echo [START] Starting Streamlit...
    start "Bike Rental - Dashboard" /D "%~dp0" cmd /k ""%VENV_PYTHON%" -m streamlit run frontend/app.py --server.port 8501 --server.headless true"
)

REM 9. Wait for frontend
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 60;$i++){try{if((Invoke-WebRequest -UseBasicParsing -Uri '%UI_URL%' -TimeoutSec 2).StatusCode -eq 200){$ok=$true;break}}catch{};Start-Sleep -Milliseconds 500};if(-not $ok){exit 1}"
if errorlevel 1 (
    echo [ERROR] Dashboard did not become ready.
    goto :FAIL
)

echo.
echo ============================================================
echo   STARTUP COMPLETE
echo   Dashboard : http://127.0.0.1:8501
echo   API Docs  : http://127.0.0.1:8000/docs
echo   Stop      : STOP_PROJECT.bat
echo ============================================================

if "%NO_BROWSER%"=="0" (
    start "" "http://127.0.0.1:8501"
    pause
)
exit /b 0

:FAIL
echo.
echo Project startup failed. Check the error above.
if "%NO_BROWSER%"=="0" pause
exit /b 1
