"""Statement-level AU extraction using the current Py-Feat Detectorv2 API.

CPU is the default so the application works on Windows computers without a
verified NVIDIA/CUDA setup. The detector is cached within the process so model
weights are not reloaded for every statement.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd

from .schema import load_config


@lru_cache(maxsize=1)
def _get_cpu_detector():
    """Build one CPU detector. Py-Feat downloads model weights on first use."""
    try:
        from feat import Detectorv2
    except ImportError as exc:
        raise RuntimeError(
            "Py-Feat is not installed. Run INSTALL_VIDEO_CPU.bat from the project "
            "folder, then check the Py-Feat model-weight terms before research use."
        ) from exc

    # No identity-recognition branch is needed for this research pipeline.
    return Detectorv2(device="cpu", identity_model=None)


def extract_statement_aus(
    video_path: str | Path,
    start_seconds: float,
    end_seconds: float,
    sample_interval: float = 0.05,
    detector=None,
) -> dict:
    """Extract median AU scores from unambiguous single-face frames in a segment.

    Frames are sampled at a fixed interval, temporarily written to JPEG files,
    and passed to Py-Feat 2.x via ``Detectorv2.detect``. Frames with zero or
    multiple detected faces are not assigned to the speaker. No face identity
    recognition is performed. Missing measurements remain NaN.
    """
    config = load_config()
    video_path = Path(video_path)
    start_seconds = float(start_seconds)
    end_seconds = float(end_seconds)
    sample_interval = float(sample_interval)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("Statement timestamps must be non-negative and end after start.")
    if sample_interval <= 0:
        raise ValueError("sample_interval must be greater than zero.")

    detector = detector if detector is not None else _get_cpu_detector()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else None
    if duration is not None and end_seconds > duration + 0.05:
        cap.release()
        raise ValueError(
            f"Statement end time ({end_seconds:.3f}s) exceeds video duration ({duration:.3f}s)."
        )

    timestamps = np.arange(start_seconds, end_seconds + 1e-9, sample_interval)
    sampled_count = int(len(timestamps))
    au_features = list(config["au_features"])
    frame_paths: list[str] = []
    frame_time_by_name: dict[str, float] = {}

    try:
        with tempfile.TemporaryDirectory(prefix="statement_au_") as temp_dir:
            for index, timestamp in enumerate(timestamps):
                cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                frame_path = Path(temp_dir) / f"frame_{index:06d}.jpg"
                if not cv2.imwrite(str(frame_path), frame):
                    continue
                frame_paths.append(str(frame_path))
                frame_time_by_name[frame_path.name] = float(timestamp)

            if not frame_paths:
                return {
                    "valid_frame_count": 0,
                    "sampled_frame_count": sampled_count,
                    "decoded_frame_count": 0,
                    "multiple_face_frame_count": 0,
                    "no_face_frame_count": 0,
                    "invalid_au_frame_count": 0,
                    "valid_frame_fraction": 0.0,
                    "frame_observations": [],
                    **{name: np.nan for name in au_features},
                }

            detections = detector.detect(
                inputs=frame_paths,
                data_type="image",
                batch_size=1,
            )
            detections = pd.DataFrame(detections).copy()

            if detections.empty:
                return {
                    "valid_frame_count": 0,
                    "sampled_frame_count": sampled_count,
                    "decoded_frame_count": len(frame_paths),
                    "multiple_face_frame_count": 0,
                    "no_face_frame_count": len(frame_paths),
                    "invalid_au_frame_count": 0,
                    "valid_frame_fraction": 0.0,
                    "frame_observations": [],
                    **{name: np.nan for name in au_features},
                }
            if "input" not in detections.columns:
                raise RuntimeError(
                    "Py-Feat output did not contain its 'input' frame-path column; "
                    "cannot safely align detections to sampled video frames."
                )

            # The current Py-Feat Detectorv2 schema exposes the AU scores below.
            au_columns = [name for name in au_features if name in detections.columns]
            missing = [name for name in au_features if name not in detections.columns]
            # Py-Feat Detectorv2 currently exposes a 20-AU set that does not
            # include AU45 (blink). AU45 remains part of the historical thesis
            # schema, but must be supplied by independent human FACS coding or
            # a separately validated detector when unavailable. Never alias it
            # to AU17/AU43 or silently substitute another AU.
            manual_or_external_aus = [name for name in missing if name == "AU45"]
            unsupported_other = [name for name in missing if name not in manual_or_external_aus]
            if unsupported_other:
                raise RuntimeError(
                    "The installed Py-Feat model does not provide required configured AU columns: "
                    f"{unsupported_other}. Do not replace these with zeros or different AUs. "
                    "Review the installed model version and the research feature protocol."
                )

            detections["_frame_name"] = detections["input"].astype(str).map(
                lambda value: Path(value).name
            )
            # Detectorv2 emits a placeholder row for a frame with no detected
            # face. Therefore, a one-row group is not enough to establish a face
            # detection: require a positive face score and a finite, positive
            # bounding box. This prevents no-face placeholders from inflating
            # the valid-frame fraction.
            face_box_columns = {"FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight", "FaceScore"}
            missing_face_columns = sorted(face_box_columns - set(detections.columns))
            if missing_face_columns:
                raise RuntimeError(
                    "Py-Feat output is missing face-detection quality columns: "
                    f"{missing_face_columns}. Cannot distinguish real face detections "
                    "from no-face placeholder rows. Verify the installed Py-Feat version."
                )

            per_frame = detections.groupby("_frame_name", dropna=True)
            accepted_rows = []
            accepted_records = []
            multiple_face_frame_count = 0
            no_face_frame_count = 0
            invalid_au_frame_count = 0
            for frame_name, group in per_frame:
                if frame_name not in frame_time_by_name:
                    continue
                if len(group) > 1:
                    multiple_face_frame_count += 1
                    continue
                row = group.iloc[0]
                face_box = pd.to_numeric(row[list(face_box_columns)], errors="coerce")
                has_face = (
                    pd.notna(face_box["FaceScore"])
                    and float(face_box["FaceScore"]) > 0
                    and all(pd.notna(face_box[column]) for column in ["FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight"])
                    and float(face_box["FaceRectWidth"]) > 0
                    and float(face_box["FaceRectHeight"]) > 0
                )
                if not has_face:
                    no_face_frame_count += 1
                    continue
                au_values = pd.to_numeric(row[au_columns], errors="coerce")
                if au_values.isna().any():
                    invalid_au_frame_count += 1
                    continue
                accepted_rows.append(au_values)
                try:
                    sampled_index = int(Path(frame_name).stem.split("_")[-1])
                except (ValueError, IndexError):
                    sampled_index = len(accepted_records)
                accepted_records.append({
                    "frame_index": sampled_index,
                    "timestamp_seconds": float(frame_time_by_name[frame_name]),
                    **{name: float(au_values[name]) if name in au_columns else np.nan for name in au_features},
                    "AU45_coding_source": (
                        "Py-Feat Detectorv2" if "AU45" in au_columns
                        else "PENDING_MANUAL_OR_VALIDATED_EXTERNAL_CODING"
                    ),
                })

            valid_frame_count = len(accepted_rows)
            if valid_frame_count:
                au_values = pd.DataFrame(accepted_rows).apply(pd.to_numeric, errors="coerce")
                au_summary = au_values.median(axis=0, skipna=True).to_dict()
            else:
                au_summary = {name: np.nan for name in au_features}
            for name in manual_or_external_aus:
                au_summary[name] = np.nan

            return {
                "valid_frame_count": valid_frame_count,
                "sampled_frame_count": sampled_count,
                "decoded_frame_count": len(frame_paths),
                "multiple_face_frame_count": multiple_face_frame_count,
                "no_face_frame_count": no_face_frame_count,
                "invalid_au_frame_count": invalid_au_frame_count,
                "valid_frame_fraction": valid_frame_count / sampled_count if sampled_count else 0.0,
                "unsupported_au_columns": missing,
                **{name: au_summary.get(name, np.nan) for name in au_features},
                "frame_observations": accepted_records,
            }
    finally:
        cap.release()
