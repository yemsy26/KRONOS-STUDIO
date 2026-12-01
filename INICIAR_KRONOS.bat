@echo off
setlocal
title KRONOS STUDIO (V1)
cd /d "%~dp0"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_kronos.ps1" -OpenBrowser %*
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%"=="0" exit /b 0

echo.
echo [KRONOS] Error al iniciar KRONOS STUDIO - codigo %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
