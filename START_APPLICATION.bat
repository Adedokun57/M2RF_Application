@echo off
setlocal
cd /d "%~dp0"
title Multimodal Statement Research Application
if not exist ".venv\Scripts\python.exe" (
  echo Application is not installed. Run INSTALL_WINDOWS.bat first.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 exit /b 1
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
pause
