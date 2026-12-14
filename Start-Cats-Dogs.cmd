@echo off
setlocal
cd /d "%~dp0"
title Cats and Dogs - Launcher

if not exist ".venv\Scripts\python.exe" (
    echo Set up the Python environment first. See "Run it locally" in README.md.
    pause
    exit /b 1
)

if not exist "pets_mobilenet.keras" (
    echo pets_mobilenet.keras is missing from the project folder.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "web_ui.py"
if errorlevel 1 (
    echo.
    echo The app could not start. The error is shown above.
    pause
    exit /b 1
)
