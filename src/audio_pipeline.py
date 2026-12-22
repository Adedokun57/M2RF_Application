"""Audio extraction, ASR/diarisation alignment and draft speech-turn utilities.

Heavy inference is intentionally run by scripts/audio_worker.py in a dedicated
`.audio_venv` so PyTorch/pyannote dependencies do not destabilise the main app.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import re
import subprocess
from typing import Iterable

import pandas as pd


class AudioWorkflowError(RuntimeError):
    """Raised when local speech processing cannot be completed safely."""


def require_audio_visual_clearance(video_record: dict) -> None:
    rights = str(video_record.get("rights_status", "")).strip().lower()
    ethics = str(video_record.get("ethics_status", "")).strip().lower()
    authorised = str(video_record.get("audio_visual_processing_authorized", "")).strip().lower() in {"true", "1", "yes", "approved"}
    allowed_rights = {"approved", "permitted", "licensed", "public_domain"}
    allowed_ethics = {"approved", "waived"}
    if rights not in allowed_rights:
        raise AudioWorkflowError("Audio processing is blocked until source-rights status is cleared.")
    if ethics not in allowed_ethics:
        raise AudioWorkflowError("Audio processing is blocked until institutional ethics status is approved or waived.")
    if not authorised:
        raise AudioWorkflowError(
            "Audio/video processing is not authorised in this interview record. Confirm that the approved ethics/consent "
            "scope explicitly covers voice processing, automatic transcription, speaker diarisation and audiovisual analysis."
        )


def overlap_seconds(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(float(end_a), float(end_b)) - max(float(start_a), float(start_b)))


def canonical_speaker_map(diarization_turns: pd.DataFrame, interview_id: str) -> dict[str, str]:
    """Map model-local speaker labels to stable pseudonyms scoped to one interview."""
    if diarization_turns.empty:
        return {}
    labels = (
        diarization_turns.sort_values("start_seconds")
        .speaker_label.astype(str).drop_duplicates().tolist()
    )
    safe_interview = re.sub(r"[^A-Za-z0-9_.-]", "_", str(interview_id))
    return {label: f"SPK_{safe_interview}_{index:02d}" for index, label in enumerate(labels, start=1)}


def assign_word_speakers(
    words: pd.DataFrame,
    diarization_turns: pd.DataFrame,
    speaker_map: dict[str, str],
    minimum_overlap: float = 0.35,
    ambiguity_margin: float = 0.10,
) -> pd.DataFrame:
    """Assign ASR words by temporal overlap with anonymous diarisation turns.

    Returns an explicit UNASSIGNED label when there is insufficient or ambiguous
    diarisation overlap. These labels do not identify a real-world person.
    """
    result = words.copy()
    if result.empty:
        for col, default in [("speaker_label", ""), ("speaker_id", "UNASSIGNED"), ("speaker_overlap", 0.0), ("speaker_assignment_status", "no_words")]:
            result[col] = default
        return result
    if diarization_turns.empty:
        result["speaker_label"] = ""
        result["speaker_id"] = "UNASSIGNED"
        result["speaker_overlap"] = 0.0
        result["speaker_assignment_status"] = "diarisation_unavailable"
        return result

    output_ids, output_scores, output_status, output_labels = [], [], [], []
    turns = diarization_turns.to_dict("records")
    for row in result.itertuples(index=False):
        wstart = float(row.start_seconds)
        wend = max(float(row.end_seconds), wstart + 0.001)
        duration = wend - wstart
        scores: dict[str, float] = {}
        for turn in turns:
            overlap = overlap_seconds(wstart, wend, turn["start_seconds"], turn["end_seconds"])
            if overlap > 0:
                label = str(turn["speaker_label"])
                scores[label] = scores.get(label, 0.0) + overlap / duration
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked or ranked[0][1] < minimum_overlap:
            output_ids.append("UNASSIGNED")
            output_scores.append(ranked[0][1] if ranked else 0.0)
            output_status.append("insufficient_temporal_overlap")
            output_labels.append("")
        elif len(ranked) > 1 and ranked[0][1] - ranked[1][1] < ambiguity_margin:
            output_ids.append("AMBIGUOUS")
            output_scores.append(ranked[0][1])
            output_status.append("overlapping_speaker_turns")
            output_labels.append("")
        else:
            label = ranked[0][0]
            output_ids.append(speaker_map.get(label, "UNASSIGNED"))
            output_scores.append(ranked[0][1])
            output_status.append("assigned_by_temporal_overlap")
            output_labels.append(label)
    result["speaker_label"] = output_labels
    result["speaker_id"] = output_ids
    result["speaker_overlap"] = output_scores
    result["speaker_assignment_status"] = output_status
    return result


def words_to_speech_turns(words: pd.DataFrame, interview_id: str, max_gap_seconds: float = 1.2) -> pd.DataFrame:
    """Group word timings into candidate speech turns; these are NOT verified claims."""
    columns = ["interview_id", "turn_id", "speaker_id", "start_seconds", "end_seconds", "transcript", "word_count", "speaker_assignment_status"]
    if words.empty:
        return pd.DataFrame(columns=columns)
    words = words.sort_values("start_seconds").reset_index(drop=True)
    groups: list[list[dict]] = []
    current: list[dict] = []
    for row in words.to_dict("records"):
        speaker = str(row.get("speaker_id", "UNASSIGNED"))
        if current:
            previous = current[-1]
            previous_speaker = str(previous.get("speaker_id", "UNASSIGNED"))
            gap = float(row["start_seconds"]) - float(previous["end_seconds"])
            previous_word = str(previous.get("word", "")).strip()
            sentence_end = bool(re.search(r"[.!?][\"')\]]*$", previous_word))
            if speaker != previous_speaker or gap > max_gap_seconds or sentence_end:
                groups.append(current)
                current = []
        current.append(row)
    if current:
        groups.append(current)

    turns = []
    for idx, group in enumerate(groups, start=1):
        speaker_ids = {str(item.get("speaker_id", "UNASSIGNED")) for item in group}
        speaker_id = next(iter(speaker_ids)) if len(speaker_ids) == 1 else "AMBIGUOUS"
        statuses = sorted({str(item.get("speaker_assignment_status", "unknown")) for item in group})
        text = " ".join(str(item.get("word", "")).strip() for item in group).strip()
        turns.append({
            "interview_id": str(interview_id),
            "turn_id": f"TURN_{idx:04d}",
            "speaker_id": speaker_id,
            "start_seconds": round(min(float(x["start_seconds"]) for x in group), 3),
            "end_seconds": round(max(float(x["end_seconds"]) for x in group), 3),
            "transcript": text,
            "word_count": len(group),
            "speaker_assignment_status": ";".join(statuses),
        })
    return pd.DataFrame(turns, columns=columns)


def import_speech_turns_as_draft_statements(
    interview_id: str,
    video_record: dict,
    turns: pd.DataFrame,
    existing: pd.DataFrame,
    selected_turn_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Convert selected ASR turns into pending statement drafts without overwriting records."""
    from .project import STATEMENT_COLUMNS, save_interview_statements

    if turns.empty:
        raise AudioWorkflowError("There are no ASR speech turns to import.")
    selected = set(str(x) for x in selected_turn_ids) if selected_turn_ids is not None else set(turns.turn_id.astype(str))
    chosen = turns.loc[turns.turn_id.astype(str).isin(selected)].copy()
    if chosen.empty:
        raise AudioWorkflowError("Select at least one speech turn to import.")

    existing_ids = set(existing.statement_id.astype(str)) if not existing.empty else set()
    rows = []
    for item in chosen.to_dict("records"):
        raw_speaker = str(item.get("speaker_id", "UNASSIGNED"))
        if raw_speaker in {"UNASSIGNED", "AMBIGUOUS", "", "nan"}:
            speaker_id = f"UNASSIGNED_{interview_id}"
        else:
            speaker_id = raw_speaker
        sid = f"{interview_id}_ASR_{str(item['turn_id']).replace('TURN_', '')}"
        if sid in existing_ids:
            continue
        rows.append({
            "statement_id": sid,
            "speaker_id": speaker_id,
            "interview_id": interview_id,
            "video_id": video_record["video_id"],
            "cohort": video_record["cohort"],
            "statement_start_seconds": float(item["start_seconds"]),
            "statement_end_seconds": float(item["end_seconds"]),
            "transcript": str(item["transcript"]),
            "language": "English",
            "label": "indeterminate",
            "annotation_status": "pending",
            "evidence_id": "",
            "include_for_training": False,
            "face_speaker_reviewed": False,
            "face_speaker_review_notes": "Imported from automatic speech recognition; human transcript, speaker, claim segmentation and evidence review required.",
        })
    if not rows:
        raise AudioWorkflowError("All selected ASR turns already exist as statement drafts.")
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True) if not existing.empty else pd.DataFrame(rows)
    saved = save_interview_statements(interview_id, video_record, combined.reindex(columns=STATEMENT_COLUMNS))
    return saved
