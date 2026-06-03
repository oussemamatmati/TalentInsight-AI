@echo off
echo ============================================
echo  TalentInsight AI - Setup and Launch Script
echo ============================================
echo.

:: Use Anaconda Python directly (full path)
set PYTHON=C:\Users\matma\anaconda3\python.exe
set PIP=C:\Users\matma\anaconda3\Scripts\pip.exe

echo [OK] Using Python: %PYTHON%
echo.

:: Install dependencies
echo [1/3] Installing Python dependencies...
cd /d "%~dp0backend"
%PYTHON% -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install failed.
    pause
    exit /b 1
)
echo [OK] Dependencies installed.
echo.

:: Start backend in background
echo [2/3] Starting backend (FastAPI on port 8000)...
start "TalentInsight Backend" cmd /k "cd /d %~dp0backend && C:\Users\matma\anaconda3\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload"

:: Wait for backend to initialize
echo Waiting for backend to initialize (ML model training ~20s)...
timeout /t 25 /nobreak

:: Open frontend
echo [3/3] Opening frontend in browser...
start "" "%~dp0frontend\index.html"

echo.
echo ============================================
echo  TalentInsight AI is running!
echo  Backend:  http://localhost:8000
echo  API Docs: http://localhost:8000/docs
echo  Frontend: Open frontend/index.html
echo ============================================
echo.
pause
