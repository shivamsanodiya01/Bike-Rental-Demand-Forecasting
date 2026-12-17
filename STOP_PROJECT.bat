@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Bike Rental Demand Forecasting - Stop Servers

set "NO_PAUSE=0"
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"

echo ====================================================================
echo   Stopping Bike Rental Demand Forecasting Servers
echo ====================================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$targets = Get-CimInstance Win32_Process | Where-Object { " ^
  "  ($_.Name -eq 'python.exe' -or $_.Name -eq 'cmd.exe') -and $_.CommandLine -and (" ^
  "    $_.CommandLine -like '*uvicorn*backend.main:app*' -or " ^
  "    $_.CommandLine -like '*streamlit*frontend/app.py*' -or " ^
  "    $_.CommandLine -like '*streamlit*frontend\app.py*'" ^
  "  )" ^
  "}; " ^
  "if (-not $targets) { " ^
  "  Write-Host '[INFO] No running Bike Rental Forecasting backend or frontend processes found.'; " ^
  "} else { " ^
  "  $py = $targets | Where-Object { $_.Name -eq 'python.exe' }; " ^
  "  $cmds = $targets | Where-Object { $_.Name -eq 'cmd.exe' }; " ^
  "  foreach ($p in $py) { " ^
  "    try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop; Write-Host ('[STOPPED] python.exe PID ' + $p.ProcessId) } catch {} " ^
  "  } " ^
  "  foreach ($c in $cmds) { " ^
  "    try { Stop-Process -Id $c.ProcessId -Force -ErrorAction Stop; Write-Host ('[STOPPED] terminal cmd.exe PID ' + $c.ProcessId) } catch {} " ^
  "  } " ^
  "  Write-Host ''; " ^
  "  Write-Host '[OK] Project backend and frontend stopped safely. Unrelated Python processes were left untouched.'; " ^
  "}"

echo.
if "%NO_PAUSE%"=="0" pause
exit /b 0
