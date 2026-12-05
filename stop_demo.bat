@echo off
setlocal EnableExtensions
title Stop EMR Biometric Demo

echo Stopping EMR Demo services on ports 3001, 5173, 8501...
powershell -NoProfile -Command "foreach ($port in 3001, 5173, 8501) { $procIds = (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue).OwningProcess | Select-Object -Unique; foreach ($p in $procIds) { if ($p -and $p -ne 0) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue; Write-Host ('Stopped PID ' + $p + ' on port ' + $port) } } }"
echo Done.
timeout /t 2 >nul
