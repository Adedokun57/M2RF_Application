"""Experimental within-video face-track / diarised-voice correspondence.

This is NOT face recognition and does not identify a person. It creates
candidate links between anonymous diarisation labels and ephemeral face tracks
by comparing speech-turn timing with Py-Feat AU25/AU26 mouth/jaw activity.
Every candidate requires human review. The correlation score is not a
probability or a validated identity confidence.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import tempfile

import cv2
import numpy as np
import pandas as pd

from .schema import load_config


class AVMatchingError(RuntimeError):
    pass


def _iou(box_a, box_b) -> float:
    ax, ay, aw, ah = [float(x) for x in box_a]
    bx, by, bw, bh = [float(x) for x in box_b]
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _make_contact_sheet(video_path: Path, detections: pd.DataFrame, output_path: Path, max_tiles: int = 24) -> None:
    if detections.empty:
        return
    frame_groups = list(detections.groupby("sample_index", sort=True))
    if len(frame_groups) > max_tiles:
        pick = np.linspace(0, len(frame_groups) - 1, max_tiles).astype(int)
        frame_groups = [frame_groups[i] for i in pick]
    cap = cv2.VideoCapture(str(video_path))
    tiles = []
    for sample_index, group in frame_groups:
        timestamp = float(group.iloc[0]["timestamp_seconds"])
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frame = cv2.resize(frame, (320, 180))
        # Coordinates are scaled from source frame to contact-sheet thumbnail.
        cap_w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1)
        cap_h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1)
        sx, sy = 320.0 / cap_w, 180.0 / cap_h
        for row in group.itertuples(index=False):
            x = int(float(row.FaceRectX) * sx)
            y = int(float(row.FaceRectY) * sy)
            w = int(float(row.FaceRectWidth) * sx)
            h = int(float(row.FaceRectHeight) * sy)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(frame, str(row.face_track_id), (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"t={timestamp:.2f}s", (6, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(frame)
    cap.release()
    if not tiles:
        return
    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    sheet = np.zeros((rows * 180, cols * 320, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        y, x = (index // cols) * 180, (index % cols) * 320
        sheet[y:y + 180, x:x + 320] = tile
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)


def extract_face_tracks(
    video_path: str | Path,
    output_dir: str | Path,
    sample_fps: float = 4.0,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    max_frames: int = 1800,
    detector=None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Detect and track visible faces; retain per-frame AUs for later aggregation.

    Tracking is geometric (bounding-box continuity) and ephemeral within this
    one video. No face embeddings, biometric identity matching or cross-video
    tracking are used.
    """
    from .video_features import _get_cpu_detector

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if sample_fps <= 0 or max_frames < 10:
        raise ValueError("sample_fps must be positive and max_frames must be at least 10.")
    detector = detector or _get_cpu_detector()
    config = load_config()
    au_features = list(config["au_features"])
    required = ["AU25", "AU26"]
    if any(name not in au_features for name in required):
        raise AVMatchingError("The configured AU feature schema must include AU25 and AU26 for experimental mouth-activity analysis.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AVMatchingError(f"OpenCV could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else None
    if end_seconds is None:
        end_seconds = duration
    if end_seconds is None or end_seconds <= start_seconds:
        cap.release()
        raise AVMatchingError("Could not determine video duration or selected analysis interval is invalid.")
    if start_seconds < 0 or (duration is not None and end_seconds > duration + 0.05):
        cap.release()
        raise AVMatchingError("The requested analysis interval is outside the video duration.")

    requested_interval = 1.0 / float(sample_fps)
    interval = max(requested_interval, (end_seconds - start_seconds) / max_frames)
    timestamps = np.arange(start_seconds, end_seconds, interval)
    sampled_times = []
    frame_paths: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="av_tracks_") as temp:
            for index, timestamp in enumerate(timestamps):
                cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                path = Path(temp) / f"sample_{index:06d}.jpg"
                if cv2.imwrite(str(path), frame):
                    frame_paths.append(str(path))
                    sampled_times.append(float(timestamp))
            cap.release()
            if not frame_paths:
                raise AVMatchingError("No video frames could be decoded in the selected interval.")
            predictions = detector.detect(inputs=frame_paths, data_type="image", batch_size=8)
            predictions = pd.DataFrame(predictions).copy()
            required_columns = {"input", "FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight", "FaceScore", "AU25", "AU26"}
            missing = sorted(required_columns - set(predictions.columns))
            if missing:
                raise AVMatchingError(f"Py-Feat output is missing columns required for face tracking/mouth synchrony: {missing}")
            au_columns = [name for name in au_features if name in predictions.columns]
            unsupported_aus = [name for name in au_features if name not in predictions.columns]
            unsupported_other = [name for name in unsupported_aus if name != "AU45"]
            if unsupported_other:
                raise AVMatchingError(f"Py-Feat output is missing configured thesis AU columns: {unsupported_other}")

            file_to_index = {Path(path).name: i for i, path in enumerate(frame_paths)}
            predictions["sample_index"] = predictions.input.astype(str).map(lambda x: file_to_index.get(Path(x).name, -1))
            predictions = predictions.loc[predictions.sample_index >= 0].copy()
            valid_rows = []
            for row in predictions.to_dict("records"):
                values = pd.to_numeric(pd.Series({k: row.get(k) for k in ["FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight", "FaceScore"]}), errors="coerce")
                if values.isna().any() or float(values.FaceScore) <= 0 or float(values.FaceRectWidth) <= 0 or float(values.FaceRectHeight) <= 0:
                    continue
                au = pd.to_numeric(pd.Series({k: row.get(k) for k in au_columns}), errors="coerce")
                if au.isna().any():
                    continue
                for feature in au_features:
                    row[feature] = float(au[feature]) if feature in au.index else np.nan
                row["AU45_coding_source"] = (
                    "Py-Feat Detectorv2" if "AU45" in au_columns
                    else "PENDING_MANUAL_OR_VALIDATED_EXTERNAL_CODING"
                )
                row["timestamp_seconds"] = sampled_times[int(row["sample_index"])]
                valid_rows.append(row)

            # Greedy IoU tracker. Track IDs are local to this video processing run.
            active_tracks: dict[str, dict] = {}
            next_track = 1
            by_frame = defaultdict(list)
            for row in valid_rows:
                by_frame[int(row["sample_index"])].append(row)
            tracked_rows = []
            for sample_index in range(len(frame_paths)):
                timestamp = sampled_times[sample_index]
                frame_dets = by_frame.get(sample_index, [])
                available = set(active_tracks)
                for row in frame_dets:
                    box = [row[k] for k in ["FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight"]]
                    choices = []
                    for track_id in available:
                        state = active_tracks[track_id]
                        gap = timestamp - state["last_time"]
                        if gap <= max(1.0, interval * 3):
                            choices.append((_iou(box, state["last_box"]), track_id))
                    choices.sort(reverse=True)
                    chosen = choices[0][1] if choices and choices[0][0] >= 0.15 else None
                    if chosen is None:
                        chosen = f"FACE_{next_track:03d}"
                        next_track += 1
                    else:
                        available.discard(chosen)
                    active_tracks[chosen] = {"last_box": box, "last_time": timestamp}
                    row["face_track_id"] = chosen
                    tracked_rows.append(row)

            samples = pd.DataFrame(tracked_rows)
            if samples.empty:
                samples = pd.DataFrame(columns=["timestamp_seconds", "sample_index", "face_track_id", *au_features, "AU45_coding_source", "mouth_activity_raw", "mouth_motion_raw"])
            else:
                samples = samples.sort_values(["face_track_id", "timestamp_seconds"]).reset_index(drop=True)
                samples["AU25"] = pd.to_numeric(samples.AU25, errors="coerce")
                samples["AU26"] = pd.to_numeric(samples.AU26, errors="coerce")
                samples["mouth_activity_raw"] = samples.AU25 + samples.AU26
                # Temporal change is a more defensible speaking-activity proxy
                # than static AU intensity. It remains a heuristic and is never
                # treated as a calibrated active-speaker probability.
                samples["mouth_motion_raw"] = np.nan
                for _, track_group in samples.groupby("face_track_id", sort=False):
                    ordered = track_group.sort_values("timestamp_seconds")
                    delta = ordered[["AU25", "AU26"]].diff().abs().sum(axis=1)
                    elapsed = ordered.timestamp_seconds.diff().replace(0, np.nan)
                    motion = delta / elapsed
                    samples.loc[ordered.index, "mouth_motion_raw"] = motion.to_numpy()
                samples = samples.sort_values(["timestamp_seconds", "face_track_id"]).reset_index(drop=True)
            frame_index = pd.DataFrame({"sample_index": range(len(frame_paths)), "timestamp_seconds": sampled_times})

            output_dir.mkdir(parents=True, exist_ok=True)
            samples_path = output_dir / "face_track_samples.csv"
            frame_index_path = output_dir / "sampled_video_frames.csv"
            sheet_path = output_dir / "face_track_contact_sheet.jpg"
            samples.to_csv(samples_path, index=False)
            frame_index.to_csv(frame_index_path, index=False)
            _make_contact_sheet(video_path, samples, sheet_path)
            meta = {
                "video_filename": video_path.name,
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "requested_sample_fps": sample_fps,
                "actual_sample_interval_seconds": interval,
                "sampled_frames": len(frame_paths),
                "detected_face_samples": len(samples),
                "face_track_count": int(samples.face_track_id.nunique()) if not samples.empty else 0,
                "au_features_stored": au_features,
                "unsupported_au_columns": unsupported_aus,
                "tracking_method": "IoU bounding-box continuity within this video only",
                "identity_recognition": False,
                "model_score_interpretation": "AU25/AU26 temporal mouth/jaw change is an exploratory synchrony proxy, not proof of speech or identity.",
            }
            (output_dir / "face_tracking_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return samples, frame_index, meta
    finally:
        if cap.isOpened():
            cap.release()


def estimate_face_speaker_candidates(
    face_samples: pd.DataFrame,
    frame_index: pd.DataFrame,
    diarization_turns: pd.DataFrame,
    min_speech_samples: int = 4,
    min_non_speech_samples: int = 4,
    min_turns: int = 2,
    analysis_interval: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Rank face-track / anonymous-speaker correspondences using AU25/AU26 motion.

    Only frames with at most one diarised speaker active are scored. Scores are
    Pearson correlations, not calibrated confidence. Every output requires
    human review before it can be used to select facial features.
    """
    columns = ["speaker_id", "face_track_id", "association_score", "speech_samples", "non_speech_samples", "distinct_speech_turns", "candidate_status", "review_status", "reviewer_notes"]
    if face_samples.empty or diarization_turns.empty:
        return pd.DataFrame(columns=columns)
    if not {"timestamp_seconds", "sample_index"}.issubset(frame_index.columns):
        raise AVMatchingError("The sampled-frame index requires timestamp_seconds and sample_index columns.")
    if analysis_interval is not None:
        interval_start, interval_end = map(float, analysis_interval)
        if interval_start < 0 or interval_end <= interval_start:
            raise AVMatchingError("The diarisation coverage interval is invalid.")
        # Crucial: frames outside the actual audio-processing interval are not
        # evidence of silence and must not be used as negative speaking samples.
        frame_index = frame_index.loc[
            pd.to_numeric(frame_index.timestamp_seconds, errors="coerce").between(
                interval_start, interval_end, inclusive="both"
            )
        ].copy()
        valid_times = set(pd.to_numeric(frame_index.timestamp_seconds, errors="coerce").dropna().astype(float))
        face_samples = face_samples.loc[
            pd.to_numeric(face_samples.timestamp_seconds, errors="coerce").astype(float).isin(valid_times)
        ].copy()
        if frame_index.empty:
            raise AVMatchingError("The face-analysis interval does not overlap the diarisation audio-processing interval.")
    turns = diarization_turns.copy()
    if "speaker_id" not in turns.columns and "speaker_label" in turns.columns:
        turns["speaker_id"] = turns.speaker_label.astype(str)
    if "speaker_id" not in turns.columns:
        raise AVMatchingError("Diarisation turns require speaker_id or speaker_label.")

    if analysis_interval is not None:
        interval_start, interval_end = map(float, analysis_interval)
        turns = turns.loc[
            (pd.to_numeric(turns.start_seconds, errors="coerce") < interval_end)
            & (pd.to_numeric(turns.end_seconds, errors="coerce") > interval_start)
        ].copy()
        if turns.empty:
            raise AVMatchingError("No diarised speaker turns overlap the selected audio-processing interval.")
    speech_by_time: dict[float, dict | None] = {}
    diar_rows = turns.to_dict("records")
    for t in frame_index.timestamp_seconds.astype(float).tolist():
        active = [
            turn for turn in diar_rows
            if float(turn["start_seconds"]) <= t <= float(turn["end_seconds"])
        ]
        # Overlapped speech is excluded because the active face cannot be
        # uniquely attributed to one diarised voice using this baseline.
        if len(active) == 1:
            speech_by_time[t] = active[0]
        elif len(active) == 0:
            speech_by_time[t] = None
        # No key is stored for overlapping speech.

    results = []
    for speaker_id in sorted(turns.speaker_id.astype(str).unique()):
        speaker_turns = turns.loc[turns.speaker_id.astype(str) == speaker_id]
        for face_track_id, group in face_samples.groupby("face_track_id"):
            xs, ys, active_turn_ids = [], [], set()
            for row in group.to_dict("records"):
                t = float(row["timestamp_seconds"])
                if t not in speech_by_time:
                    continue
                active_record = speech_by_time[t]
                if active_record is None:
                    target = 0
                else:
                    target = int(str(active_record.get("speaker_id", "")) == speaker_id)
                    if target:
                        active_turn_ids.add((float(active_record["start_seconds"]), float(active_record["end_seconds"])))
                mouth_motion = pd.to_numeric(pd.Series([row.get("mouth_motion_raw")]), errors="coerce").iloc[0]
                if pd.isna(mouth_motion):
                    # Compatibility fallback for previously saved pilot files.
                    mouth_motion = pd.to_numeric(pd.Series([row.get("mouth_activity_raw")]), errors="coerce").iloc[0]
                if pd.notna(mouth_motion):
                    xs.append(float(mouth_motion))
                    ys.append(target)
            speech_n = int(sum(ys))
            non_speech_n = int(len(ys) - speech_n)
            score = np.nan
            if speech_n >= min_speech_samples and non_speech_n >= min_non_speech_samples and np.std(xs) > 1e-8 and np.std(ys) > 0:
                score = float(np.corrcoef(np.asarray(xs), np.asarray(ys))[0, 1])
            enough = speech_n >= min_speech_samples and non_speech_n >= min_non_speech_samples and len(active_turn_ids) >= min_turns
            results.append({
                "speaker_id": speaker_id,
                "face_track_id": str(face_track_id),
                "association_score": score,
                "speech_samples": speech_n,
                "non_speech_samples": non_speech_n,
                "distinct_speech_turns": len(active_turn_ids),
                "candidate_status": "candidate_requires_human_review" if enough and pd.notna(score) and score > 0 else "insufficient_or_no_positive_synchrony",
                "review_status": "pending",
                "reviewer_notes": "Correlation of AU25/AU26 temporal mouth/jaw change with diarised speech activity inside the processed audio interval; exploratory ranking only, not a probability or identity determination.",
            })
    output = pd.DataFrame(results, columns=columns)
    if not output.empty:
        output = output.sort_values(["speaker_id", "association_score"], ascending=[True, False], na_position="last").reset_index(drop=True)
        output["rank_for_speaker"] = output.groupby("speaker_id").cumcount() + 1
    return output
