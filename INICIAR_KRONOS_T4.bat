@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\kaggle\launch.py
if errorlevel 1 (
    echo No se pudo iniciar KRONOS T4. No se activo la GPU del PC.
    pause
    exit /b 1
)
