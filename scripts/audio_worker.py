"""Local CPU worker for faster-whisper ASR and pyannote speaker diarisation.

Run only inside the dedicated .audio_venv. No recording is uploaded to a service.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio_pipeline import assign_word_speakers, canonical_speaker_map, words_to_speech_turns


def shift_timestamps_to_video_timeline(*frames: pd.DataFrame, offset_seconds: float) -> None:
    """Mutate frame timing columns from excerpt-relative to original-video time."""
    offset = float(offset_seconds)
    if offset < 0:
        raise ValueError("The excerpt offset cannot be negative.")
    if not offset:
        return
    for frame in frames:
        for time_col in ("start_seconds", "end_seconds"):
            if time_col in frame.columns and not frame.empty:
                frame[time_col] = pd.to_numeric(frame[time_col], errors="coerce") + offset


def extract_audio(video_path: Path, wav_path: Path, start_seconds: float = 0.0, end_seconds: float | None = None) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and ensure ffmpeg.exe is available on PATH.")
    if start_seconds < 0 or (end_seconds is not None and end_seconds <= start_seconds):
        raise ValueError("The audio extraction interval is invalid.")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    if start_seconds > 0:
        command.extend(["-ss", f"{start_seconds:.3f}"])
    command.extend(["-i", str(video_path)])
    if end_seconds is not None:
        command.extend(["-t", f"{end_seconds - start_seconds:.3f}"])
    command.extend(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not wav_path.exists():
        raise RuntimeError("FFmpeg could not extract audio: " + (result.stderr[-1800:] or "unknown error"))


def transcribe(wav_path: Path, model_size: str, language: str | None) -> tuple[pd.DataFrame, dict]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed in the audio environment. Run INSTALL_AUDIO_CPU.bat.") from exc

    cpu_threads = max(1, min(8, (os.cpu_count() or 4) - 1))
    model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=cpu_threads, num_workers=1)
    segments, info = model.transcribe(
        str(wav_path),
        language=language or None,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    rows = []
    segment_rows = []
    for segment_index, segment in enumerate(segments, start=1):
        segment_rows.append({
            "asr_segment_id": f"ASRSEG_{segment_index:06d}",
            "start_seconds": float(segment.start),
            "end_seconds": float(segment.end),
            "transcript": str(segment.text).strip(),
            "avg_logprob": float(getattr(segment, "avg_logprob", 0.0)),
            "no_speech_probability": float(getattr(segment, "no_speech_prob", 0.0)),
        })
        if segment.words:
            for word_index, word in enumerate(segment.words, start=1):
                if word.start is None or word.end is None:
                    continue
                rows.append({
                    "asr_segment_id": f"ASRSEG_{segment_index:06d}",
                    "word_index": word_index,
                    "start_seconds": float(word.start),
                    "end_seconds": float(word.end),
                    "word": str(word.word),
                    "word_probability": float(word.probability) if word.probability is not None else None,
                })
        else:
            # Preserve segment-level text where word-level alignment is unavailable.
            rows.append({
                "asr_segment_id": f"ASRSEG_{segment_index:06d}",
                "word_index": 1,
                "start_seconds": float(segment.start),
                "end_seconds": float(segment.end),
                "word": str(segment.text).strip(),
                "word_probability": None,
            })
    meta = {
        "language": getattr(info, "language", None),
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "duration_seconds": float(getattr(info, "duration", 0.0) or 0.0),
        "model_size": model_size,
        "backend": "faster-whisper / CTranslate2 / CPU int8",
        "word_timestamps_requested": True,
        "vad_filter": True,
    }
    return pd.DataFrame(rows), {"segments": pd.DataFrame(segment_rows), "metadata": meta}


def diarize(wav_path: Path, token: str) -> tuple[pd.DataFrame, dict]:
    if not token:
        raise RuntimeError("Speaker diarisation requires a Hugging Face access token. Accept the pyannote model conditions first, then enter HF_TOKEN in the application.")
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError("pyannote.audio is not installed in the audio environment. Run INSTALL_AUDIO_CPU.bat.") from exc

    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=token)
    if pipeline is None:
        raise RuntimeError("The pyannote pipeline could not be loaded. Check model access conditions and the Hugging Face token.")
    pipeline.to(torch.device("cpu"))
    output = pipeline(str(wav_path))
    annotation = getattr(output, "speaker_diarization", output)
    raw_rows = []
    for turn, _, label in annotation.itertracks(yield_label=True):
        raw_rows.append({
            "start_seconds": float(turn.start),
            "end_seconds": float(turn.end),
            "speaker_label": str(label),
        })
    raw = pd.DataFrame(raw_rows, columns=["start_seconds", "end_seconds", "speaker_label"])
    meta = {
        "backend": "pyannote.audio",
        "model": "pyannote/speaker-diarization-community-1",
        "device": "cpu",
        "turn_count": int(len(raw)),
        "speaker_count": int(raw.speaker_label.nunique()) if not raw.empty else 0,
        "token_persisted": False,
    }
    return raw, meta


def run(args) -> None:
    video = Path(args.video).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    out.mkdir(parents=True, exist_ok=True)
    if args.start_seconds < 0 or (args.end_seconds is not None and args.end_seconds <= args.start_seconds):
        raise ValueError("The requested audio interval is invalid.")
    with tempfile.TemporaryDirectory(prefix="audio_extract_") as temp:
        wav = Path(temp) / "interview_audio_16khz_mono.wav"
        extract_audio(video, wav, args.start_seconds, args.end_seconds)
        words, asr_result = transcribe(wav, args.model, args.language)
        raw_diarization, diarization_meta = diarize(wav, os.environ.get("HF_TOKEN", "")) if not args.transcription_only else (pd.DataFrame(columns=["start_seconds", "end_seconds", "speaker_label"]), {"skipped": True})

        # Model timestamps are relative to the extracted audio clip; translate
        # them to the registered video's absolute timeline before storing.
        shift_timestamps_to_video_timeline(
            words, asr_result["segments"], raw_diarization,
            offset_seconds=args.start_seconds,
        )

        mapping = canonical_speaker_map(raw_diarization, args.interview_id)
        diarization = raw_diarization.copy()
        if not diarization.empty:
            diarization["speaker_id"] = diarization.speaker_label.map(mapping)
            diarization["interview_id"] = args.interview_id
            diarization = diarization[["interview_id", "start_seconds", "end_seconds", "speaker_label", "speaker_id"]]
        words = words.sort_values("start_seconds") if not words.empty else words
        if not words.empty:
            words["interview_id"] = args.interview_id
        assigned = assign_word_speakers(words, raw_diarization, mapping)
        if not assigned.empty:
            assigned.insert(0, "interview_id", args.interview_id)
        turns = words_to_speech_turns(assigned, args.interview_id)

        # Persist stable, interview-scoped pseudonyms; do not persist Hugging Face credentials.
        words_path = out / "transcript_words.csv"
        segments_path = out / "transcription_segments.csv"
        diar_path = out / "diarization_turns.csv"
        turns_path = out / "transcript_turns.csv"
        original_turns_path = out / "transcript_turns_asr_original.csv"
        map_path = out / "speaker_label_map.csv"
        assigned.to_csv(words_path, index=False)
        asr_result["segments"].to_csv(segments_path, index=False)
        diarization.to_csv(diar_path, index=False)
        turns.to_csv(turns_path, index=False)
        turns.to_csv(original_turns_path, index=False)
        pd.DataFrame([{"speaker_label": k, "speaker_id": v} for k, v in mapping.items()]).to_csv(map_path, index=False)
        metadata = {
            "interview_id": args.interview_id,
            "video_filename": video.name,
            "source_interval_start_seconds": args.start_seconds,
            "source_interval_end_seconds": args.end_seconds,
            "timestamps_saved_on_original_video_timeline": True,
            "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            "audio_derivative": "Temporary 16 kHz mono WAV removed after processing",
            "transcription": asr_result["metadata"],
            "diarisation": diarization_meta,
            "turns_created": int(len(turns)),
            "speaker_ids": sorted(set(diarization.speaker_id.astype(str))) if not diarization.empty else [],
            "manual_review_required": True,
            "warnings": [
                "ASR transcript requires human correction before use as a study transcript.",
                "Diarisation labels are anonymous within this interview and are not real-world identity claims.",
                "Speaker assignment to ASR words is based on temporal overlap and must be reviewed.",
                "Speech turns are candidate segments, not necessarily atomic factual statements.",
            ],
        }
        (out / "audio_processing_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps({"output_dir": str(out), "words": len(assigned), "diarization_turns": len(diarization), "transcript_turns": len(turns), "metadata": str(out / 'audio_processing_metadata.json')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Local ASR and speaker diarisation worker")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--interview-id", required=True)
    parser.add_argument("--model", choices=["tiny", "base", "small", "medium"], default="base")
    parser.add_argument("--language", default="en", help="Language code, e.g. en; use auto for language detection")
    parser.add_argument("--transcription-only", action="store_true")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--end-seconds", type=float, default=None, help="Optional end time on original video timeline; omit to process to end of file.")
    args = parser.parse_args()
    if args.language.lower() == "auto":
        args.language = None
    run(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"AUDIO_WORKER_ERROR: {exc}", file=sys.stderr)
        raise
