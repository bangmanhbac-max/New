@echo off
setlocal EnableExtensions
title EMR Biometric Demo - First-Time Setup
cd /d "%~dp0"

echo ============================================================
echo   EMR Biometric Authentication - First-Time Setup (Windows)
echo ============================================================
echo.

if not exist "%~dp0.env" if exist "%~dp0.env.example" (
    copy /Y "%~dp0.env.example" "%~dp0.env" >nul
    echo [0/3] Created root .env from .env.example
)
if not exist "%~dp0backend\.env" if exist "%~dp0backend\.env.example" (
    copy /Y "%~dp0backend\.env.example" "%~dp0backend\.env" >nul
    echo [0/3] Created backend\.env from backend\.env.example
)

REM Ensure Bun is on PATH if installed in default user location
if exist "%USERPROFILE%\.bun\bin\bun.exe" (
    set "PATH=%USERPROFILE%\.bun\bin;%PATH%"
)

where bun >nul 2>nul
if errorlevel 1 (
    echo [1/3] Bun not found. Installing Bun...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm bun.sh/install.ps1 | iex"
    if exist "%USERPROFILE%\.bun\bin\bun.exe" (
        set "PATH=%USERPROFILE%\.bun\bin;%PATH%"
    ) else (
        echo [ERROR] Bun installation failed or requires a terminal restart.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Bun is already installed.
)

echo.
echo [2/3] Installing backend and frontend dependencies...
call bun install
if errorlevel 1 (
    echo [ERROR] bun install failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Setting up Python 3.12 virtual environment for Streamlit AI...
cd /d "%~dp0streamlit_app"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create Python 3.12 venv. Make sure Python 3.12 is installed.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install -r requirements.txt failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Setup complete! Double-click "start_demo.bat" to run.
echo ============================================================
pause
