@echo off
setlocal EnableExtensions
title EMR Biometric Demo Launcher
cd /d "%~dp0"

if exist "%USERPROFILE%\.bun\bin\bun.exe" (
    set "PATH=%USERPROFILE%\.bun\bin;%PATH%"
)

where bun >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Bun is not installed. Run "setup_demo.bat" first.
    pause
    exit /b 1
)

if not exist "%~dp0node_modules" if not exist "%~dp0frontend\node_modules" (
    echo [ERROR] JS dependencies not installed. Run "setup_demo.bat" first.
    pause
    exit /b 1
)

if not exist "%~dp0streamlit_app\.venv\Scripts\python.exe" (
    echo [ERROR] Python .venv not found. Run "setup_demo.bat" first.
    pause
    exit /b 1
)

echo Starting EMR Biometric Demo services...
echo   - Backend API      : http://localhost:3001
echo   - Web Portal       : http://localhost:5173
echo   - AI Face Scanner  : http://localhost:8501
echo.

start "EMR Backend (:3001)" /D "%~dp0backend" cmd /k "set PATH=%PATH% && bun run dev"
start "EMR Frontend (:5173)" /D "%~dp0frontend" cmd /k "set PATH=%PATH% && bun run dev"
start "EMR AI Scanner (:8501)" /D "%~dp0streamlit_app" cmd /k "set PATH=%PATH% && .venv\Scripts\python.exe -m streamlit run app.py"

echo Waiting for services to come online...
powershell -NoProfile -Command "$deadline = (Get-Date).AddSeconds(25); while ((Get-Date) -lt $deadline) { try { $b = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://localhost:3001/health'; $f = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://localhost:5173'; if ($b.StatusCode -eq 200 -and $f.StatusCode -eq 200) { break } } catch {}; Start-Sleep -Milliseconds 700 }"

echo Opening Web Demo in your browser: http://localhost:5173
start "" "http://localhost:5173"

echo.
echo All 3 windows are running. Double-click "stop_demo.bat" when you finish.
timeout /t 4 >nul
