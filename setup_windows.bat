@echo off
setlocal
cd /d "%~dp0"

echo ==============================================
echo   VisionGuard Person Detection - Setup
echo ==============================================
echo.

where py >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON_CMD=py"
) else (
    where python >nul 2>&1
    if %errorlevel% neq 0 (
        echo [ERROR] Python was not found.
        echo Install Python 3.10, 3.11, or 3.12 from python.org.
        echo During installation, enable "Add Python to PATH".
        pause
        exit /b 1
    )
    set "PYTHON_CMD=python"
)

echo [1/4] Creating virtual environment...
if not exist ".venv\Scripts\python.exe" (
    %PYTHON_CMD% -m venv .venv
    if %errorlevel% neq 0 goto :error
) else (
    echo Virtual environment already exists.
)

echo [2/4] Updating pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if %errorlevel% neq 0 goto :error

echo [3/4] Installing application packages...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %errorlevel% neq 0 goto :error

echo [4/4] Checking installation...
".venv\Scripts\python.exe" check_system.py
if %errorlevel% neq 0 goto :error

echo.
echo ==============================================
echo Setup completed successfully.
echo Double-click run_windows.bat to start.
echo The YOLO model downloads automatically on first use.
echo ==============================================
pause
exit /b 0

:error
echo.
echo [ERROR] Setup did not complete.
echo Check the messages above and your internet connection.
pause
exit /b 1
