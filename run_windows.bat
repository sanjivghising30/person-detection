@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The app is not installed yet.
    echo Starting setup...
    call setup_windows.bat
    if %errorlevel% neq 0 exit /b 1
)

".venv\Scripts\python.exe" main.py
if %errorlevel% neq 0 (
    echo.
    echo The app closed because of an error.
    pause
)
