@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Install M2RF multiclass benchmark algorithms

echo ============================================================
echo  OPTIONAL M2RF BENCHMARK MODELS - CPU FIRST
echo  Installs XGBoost, CatBoost and LightGBM into the core .venv.
echo ============================================================
echo.
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Core application environment not found.
  echo Run INSTALL_WINDOWS.bat first.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :failed
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed
python -m pip install -r requirements-benchmarks.txt
if errorlevel 1 goto :failed
python -c "import xgboost, catboost, lightgbm; print('XGBoost:', xgboost.__version__); print('CatBoost:', catboost.__version__); print('LightGBM:', lightgbm.__version__)"
if errorlevel 1 goto :failed
echo.
echo Optional multiclass benchmark learners installed successfully.
echo Restart the dashboard and use Model training & evaluation > Train motive-driven M2RF + 4 benchmarks.
echo Ten-fold participant-grouped hyperparameter tuning can be CPU-intensive.
echo.
pause
exit /b 0
:failed
echo.
echo One or more optional benchmark packages could not be installed.
echo Review the error above and confirm 64-bit Python plus the Microsoft Visual C++ runtime where required.
pause
exit /b 1
