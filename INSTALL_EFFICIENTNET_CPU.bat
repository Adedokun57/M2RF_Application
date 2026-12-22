@echo off
cd /d %~dp0
echo Installing CPU-only PyTorch and torchvision for EfficientNet-B0...
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install pillow
if errorlevel 1 (
  echo Installation failed. Check Python version and PyTorch compatibility.
  pause
  exit /b 1
)
echo.
echo EfficientNet dependencies installed. Run CHECK_INSTALLATION.bat, then START_APPLICATION.bat.
pause
