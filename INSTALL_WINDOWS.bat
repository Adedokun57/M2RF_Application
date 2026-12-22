@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Install Multimodal Statement Research Application

echo ============================================================
echo  LOCAL WINDOWS INSTALLER - CORE RESEARCH APPLICATION
echo  Designed for 16 GB RAM; CPU-first, GPU not required.
echo ============================================================
echo.

where py >nul 2>&1
if errorlevel 1 (
  echo ERROR: The Windows Python Launcher ^(py^) was not found.
  echo Install Python 3.11 64-bit from https://www.python.org/downloads/windows/
  echo During setup, enable the Python Launcher and pip, then run this file again.
  pause
  exit /b 1
)

set "PYVER="
py -3.11 --version >nul 2>&1
if not errorlevel 1 set "PYVER=3.11"
if not defined PYVER (
  py -3.12 --version >nul 2>&1
  if not errorlevel 1 set "PYVER=3.12"
)
if not defined PYVER (
  py -3.13 --version >nul 2>&1
  if not errorlevel 1 set "PYVER=3.13"
)
if not defined PYVER (
  echo ERROR: Python 3.11, 3.12 or 3.13 was not detected.
  echo Recommended: Python 3.11 64-bit. Py-Feat currently documents testing on 3.11-3.13.
  echo Download: https://www.python.org/downloads/windows/
  pause
  exit /b 1
)

echo Using Python %PYVER%.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)"
  if errorlevel 1 (
    echo ERROR: The existing .venv uses an unsupported Python version.
    echo Close the application, delete only the .venv folder, then rerun this installer.
    pause
    exit /b 1
  )
  echo Existing compatible project virtual environment found.
) else (
  echo Creating an isolated virtual environment...
  py -%PYVER% -m venv .venv
  if errorlevel 1 goto :failed
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :failed

echo.
echo Updating pip, setuptools and wheel...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed

echo.
echo Installing core application dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Initialising the local research folders...
python cli.py init
if errorlevel 1 goto :failed

echo.
echo Running automated tests...
python -m pytest -q
if errorlevel 1 goto :failed

echo.
echo Running installation and hardware checks...
python scripts\system_check.py
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo CORE INSTALLATION COMPLETED.
echo.
echo Next: double-click START_APPLICATION.bat to open the dashboard.
echo Optional: run INSTALL_VIDEO_CPU.bat to install Py-Feat video/AU support.
echo LIWC is separate licensed software and must be installed/configured separately.
echo ============================================================
pause
exit /b 0

:failed
echo.
echo INSTALLATION DID NOT COMPLETE. Read the error above.
echo If needed, send the contents of logs\system_check.txt for troubleshooting.
pause
exit /b 1
