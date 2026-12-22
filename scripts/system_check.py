"""Local Windows/Linux environment diagnostic; no files or network are accessed."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def total_memory_gb() -> float | None:
    if os.name == "nt":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / (1024**3), 2)
    else:
        try:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 2)
        except (ValueError, OSError, AttributeError):
            return None
    return None


def main() -> int:
    core = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "sklearn",
        "joblib": "joblib",
        "streamlit": "streamlit",
        "OpenCV": "cv2",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
    }
    checks = {name: importlib.util.find_spec(module) is not None for name, module in core.items()}
    optional = {
        "PyTorch": importlib.util.find_spec("torch") is not None,
        "Py-Feat": importlib.util.find_spec("feat") is not None,
    }
    memory = total_memory_gb()
    disk = shutil.disk_usage(ROOT)
    python_ok = (3, 11) <= sys.version_info[:2] < (3, 14)

    audio_python = ROOT / (".audio_venv/Scripts/python.exe" if os.name == "nt" else ".audio_venv/bin/python")
    audio_env = {"environment_exists": audio_python.exists(), "ffmpeg_on_path": shutil.which("ffmpeg") is not None}
    liwc_cli = {
        "cli_on_path": shutil.which("LIWC-22-cli") is not None or shutil.which("LIWC-22-cli.exe") is not None,
        "note": "LIWC-22 academic CLI is optional, separately licensed, and may be configured by an explicit executable path in the application.",
    }
    if audio_python.exists():
        try:
            probe = __import__("subprocess").run(
                [str(audio_python), "-c", "import faster_whisper, pyannote.audio, torch; print(torch.__version__); print('audio imports OK')"],
                capture_output=True, text=True, timeout=60,
            )
            audio_env["dependency_imports_ok"] = probe.returncode == 0
            audio_env["dependency_probe_output"] = (probe.stdout + probe.stderr)[-1500:]
        except Exception as exc:
            audio_env["dependency_imports_ok"] = False
            audio_env["dependency_probe_error"] = str(exc)
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "operating_system": platform.platform(),
        "python": platform.python_version(),
        "python_version_supported_for_this_package": python_ok,
        "total_ram_gb": memory,
        "free_disk_gb": round(disk.free / (1024**3), 2),
        "core_dependencies": checks,
        "optional_video_dependencies": optional,
        "optional_audio_dependencies": audio_env,
        "optional_liwc22_cli": liwc_cli,
        "gpu_mode": "CPU-first; GPU is not required and has not been configured.",
    }

    if optional["PyTorch"]:
        try:
            import torch
            report["pytorch_version"] = torch.__version__
            report["cuda_available"] = bool(torch.cuda.is_available())
        except Exception as exc:  # report an optional stack fault clearly
            report["pytorch_check_error"] = str(exc)

    print("LOCAL INSTALLATION CHECK")
    print("=" * 64)
    for key, value in report.items():
        print(f"{key}: {json.dumps(value, ensure_ascii=False)}")

    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "system_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    missing = [name for name, present in checks.items() if not present]
    if not python_ok:
        print("WARNING: Use Python 3.11, 3.12 or 3.13 for the tested package range.")
    if memory is not None and memory < 12:
        print("WARNING: Less than 12 GB RAM detected; video processing may be constrained.")
    if not python_ok:
        print("ERROR: Python 3.11, 3.12 or 3.13 is required for this package edition.")
        return 1
    if missing:
        print("ERROR: Missing core dependencies:", ", ".join(missing))
        return 1
    if not optional["Py-Feat"]:
        print("NOTE: Optional video/AU dependencies are not installed. The core dashboard remains available.")
    if not audio_env["environment_exists"]:
        print("NOTE: Optional audio environment is not installed. Run INSTALL_AUDIO_CPU.bat to enable local transcription/diarisation.")
    elif not audio_env.get("dependency_imports_ok", False):
        print("WARNING: Audio environment exists but one or more audio dependencies failed the import check.")
    if not audio_env["ffmpeg_on_path"]:
        print("NOTE: FFmpeg is not on PATH; local audio extraction from video is unavailable until it is installed.")
    print("Core dependency check: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
