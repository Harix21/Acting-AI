@echo off
REM Simple startup script for Acting AI Face Expression Detector

echo.
echo ============================================================
echo  Acting AI - Face Expression Detector
echo ============================================================
echo.

echo Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

echo Installing dependencies...
python -m pip install -q flask opencv-python numpy pillow

echo.
echo ============================================================
echo  Starting server...
echo ============================================================
echo.
echo Opening: http://localhost:5000
echo.
echo Press Ctrl+C to stop
echo.

timeout /t 2 /nobreak

start http://localhost:5000

python app.py

pause
