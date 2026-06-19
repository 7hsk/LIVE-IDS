@echo off
REM DeepGuard Live — Desktop IDS Launcher
REM Must run as Administrator for Scapy packet capture

echo.
echo ================================================================================
echo              DeepGuard Live — Real-Time Network IDS
echo                           by doom
echo ================================================================================
echo.
echo [!] This app requires Administrator privileges for live packet capture.
echo.
echo Initializing...
cd /d "%~dp0"

REM Launch using the venv python directly
"%~dp0venv\Scripts\python.exe" "%~dp0live_ids_desktop.py"

REM Keep window open on error
if %errorlevel% neq 0 (
    echo.
    echo Error: Application failed to start (code %errorlevel%)
    echo Make sure the venv is set up and models are trained.
    echo.
    pause
)
