@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Install CPU Video and Facial AU Dependencies

echo ============================================================
echo  OPTIONAL VIDEO / AU COMPONENT - CPU MODE
echo  No NVIDIA GPU is required. CPU mode is the default.
echo ============================================================
echo.
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Core application is not installed.
  echo Run INSTALL_WINDOWS.bat first.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :failed

echo This installs CPU PyTorch and the Py-Feat package only.
echo Pretrained model weights are downloaded on first actual extraction.
echo Review docs\VIDEO_FEATURES_SETUP.md and the current model-weight terms first.
echo.
choice /C YN /M "Continue with the optional CPU video installation"
if errorlevel 2 exit /b 0

echo.
echo Installing CPU-only PyTorch wheels...
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :failed

echo.
echo Installing Py-Feat...
python -m pip install py-feat
if errorlevel 1 goto :failed

echo.
echo Checking Py-Feat 2.x and CPU PyTorch imports...
python -c "import torch; from feat import Detectorv2; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Detectorv2 import: OK; CPU is the configured extraction device.')"
if errorlevel 1 goto :failed

echo.
echo Optional video package installation completed.
echo The first AU extraction may download/cache pretrained model weights.
echo Do not process identifiable research material until ethics, rights and licences are cleared.
echo.
pause
exit /b 0

:failed
echo.
echo Optional video installation failed. The core dashboard should still work.
echo Check your Internet connection, Python version and Py-Feat documentation.
pause
exit /b 1
