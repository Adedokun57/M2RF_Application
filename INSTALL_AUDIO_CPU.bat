@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Install Local ASR and Speaker Diarisation - CPU

echo ============================================================
echo  OPTIONAL AUDIO PROCESSING ENVIRONMENT - CPU MODE
echo  faster-whisper transcription + pyannote diarisation
echo  A separate environment protects the main app/Py-Feat setup.
echo ============================================================
echo.
where py >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python Launcher was not found. Install Python 3.11 64-bit first.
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
  echo ERROR: Python 3.11, 3.12 or 3.13 is required.
  pause
  exit /b 1
)

echo.
echo Before diarisation, create a Hugging Face account and accept the model conditions:
echo https://huggingface.co/pyannote/speaker-diarization-community-1
echo Then create a READ token at: https://huggingface.co/settings/tokens
echo The app will request this token for a processing run. It is not stored in project files.
echo.
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo WARNING: FFmpeg was not found on PATH.
  echo Install FFmpeg for Windows and reopen the terminal before processing videos.
  echo Download/build information: https://www.gyan.dev/ffmpeg/builds/
  echo The ASR/diarisation worker will not run without ffmpeg.exe.
  echo.
)

if not exist ".audio_venv\Scripts\python.exe" (
  echo Creating isolated audio environment with Python %PYVER%...
  py -%PYVER% -m venv .audio_venv
  if errorlevel 1 goto :failed
) else (
  echo Existing audio virtual environment found.
)

".audio_venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed

echo.
echo Installing CPU-only PyTorch and Torchaudio...
".audio_venv\Scripts\python.exe" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :failed

echo.
echo Installing faster-whisper and pyannote.audio...
".audio_venv\Scripts\python.exe" -m pip install "faster-whisper>=1.1,<2" "pyannote.audio>=4.0,<5.0"
if errorlevel 1 goto :failed

echo.
echo Checking audio imports...
".audio_venv\Scripts\python.exe" -c "import torch; import faster_whisper; import pyannote.audio; print('torch', torch.__version__); print('faster-whisper import: OK'); print('pyannote.audio import: OK'); print('CUDA available:', torch.cuda.is_available())"
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo AUDIO ENVIRONMENT INSTALLED.
echo Next: ensure ffmpeg.exe is on PATH, start the app, open Audio ^& Speaker Analysis,
echo and enter your Hugging Face READ token to run diarisation.
echo The first model use downloads model weights; after caching, inference runs locally.
echo ============================================================
pause
exit /b 0

:failed
echo.
echo AUDIO INSTALLATION FAILED. The core application environment is unaffected.
echo Review the error, Python compatibility and the documentation.
pause
exit /b 1
