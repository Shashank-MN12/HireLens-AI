@echo off
setlocal
cd /d "%~dp0"
title HireLens AI

echo ============================================
echo   HireLens AI - starting the application
echo ============================================
echo.

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo This project needs Python 3.10 or newer. Install it and double-click this file again.
    goto finish
)

set "PYTHONPATH=%CD%\.hirelens_packages;%PYTHONPATH%"

if not exist ".hirelens_packages\hirelens_ready.txt" (
    echo Installing required packages. This may take a few minutes the first time...
    python -m pip install --upgrade --target ".hirelens_packages" -r requirements.txt
    if errorlevel 1 goto setup_error
    if not exist ".hirelens_packages" mkdir ".hirelens_packages"
    echo ready> ".hirelens_packages\hirelens_ready.txt"
)

if not exist "data\processed\synthetic_pairs.csv" (
    echo Preparing the example dataset...
    python scripts\prepare_data.py
    if errorlevel 1 goto setup_error
)

if not exist "models\hirelens_model.joblib" (
    echo Training the model for the first time...
    python scripts\train_model.py
    if errorlevel 1 goto setup_error
)

echo.
echo HireLens AI is opening in your browser. Keep this window open while using it.
echo Close this window when you are finished.
echo If the browser does not open, go to http://localhost:8501
echo.
python -m streamlit run app.py --global.developmentMode false --server.address 127.0.0.1 --server.port 8501
goto finish

:setup_error
echo.
echo HireLens AI could not start. Read the error above, check your internet connection
echo for the first-time package installation, then double-click this file again.

:finish
echo.
pause
endlocal
