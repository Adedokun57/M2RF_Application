"""Local project workspace and interview-level processing orchestration.

All paths are local to the project directory. No network services or cloud
storage are required by this module.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import re
import shutil
import json

import numpy as np
import pandas as pd

from .schema import ROOT, load_config
from .video_features import extract_statement_aus

DATA = ROOT / "data"
METADATA = DATA / "metadata"
RAW_VIDEOS = DATA / "raw_videos"
PROCESSED = DATA / "processed"
TEMPLATES = DATA / "templates"

VIDEO_COLUMNS = [
    "video_id", "interview_id", "cohort", "source_type", "source_url",
    "retrieval_date", "local_video_path", "duration_seconds", "rights_status",
    "ethics_status", "processing_status", "audio_visual_processing_authorized",
    "audio_visual_authorization_reference",
]
STATEMENT_COLUMNS = [
    "statement_id", "speaker_id", "participant_id", "interview_id", "video_id", "cohort",
    "statement_start_seconds", "statement_end_seconds", "transcript", "language",
    "label", "annotation_status", "evidence_id", "include_for_training",
    "face_speaker_reviewed", "face_speaker_review_notes",
    "evidence_source", "evidence_justification", "reviewer_decision", "reviewer_id", "adjudicated_at",
    "include_for_multiclass_training", "final_adjudication_status", "adjudicator_id",
    "resolution_method", "resolution_rationale", "resolved_at_utc", "reviewer_count",
    "motive_label", "motive_evidence_reference", "motive_adjudication_status", "motive_adjudicator_id",
    "motive_resolution_method", "motive_resolution_rationale", "motive_resolved_at_utc",
    "motive_reviewer_count", "include_for_m2rf_training",
]
KEYS = ["statement_id", "speaker_id"]
APPROVED_RIGHTS = {"approved", "permitted", "licensed", "public_domain"}
APPROVED_ETHICS = {"approved", "waived"}

REVIEWER_ANNOTATION_COLUMNS = [
    "annotation_id", "statement_id", "reviewer_id", "label", "evidence_id",
    "evidence_source", "evidence_justification", "reviewer_notes",
    "annotation_timestamp_utc", "motive_label", "motive_justification", "motive_evidence_reference",
]
RESOLUTION_COLUMNS = [
    "resolution_id", "statement_id", "final_label", "resolution_status",
    "resolution_method", "adjudicator_id", "resolution_rationale",
    "evidence_id", "evidence_source", "include_for_binary_training",
    "include_for_multiclass_training", "reviewer_count", "reviewer_labels_json",
    "final_motive_label", "final_motive_evidence_reference", "motive_resolution_method", "motive_resolution_rationale",
    "include_for_m2rf_training", "motive_reviewer_count", "reviewer_motive_labels_json",
    "resolved_at_utc",
]
VALID_EVIDENCE_LABELS = {"verified_truth", "verified_falsehood", "indeterminate"}
VALID_MOTIVE_LABELS = {"truth", "intentional_lie", "uncertain_unintentional_falsehood", "motive_unresolved"}
M2RF_MOTIVE_LABELS = {"truth", "intentional_lie", "uncertain_unintentional_falsehood"}


class ProjectWorkflowError(ValueError):
    """Raised when a project/interview workflow cannot safely continue."""


def ensure_project_structure() -> None:
    """Create standard folders and initialise working metadata from templates."""
    for folder in [METADATA, RAW_VIDEOS, PROCESSED, DATA / "frames", ROOT / "models", ROOT / "results", ROOT / "logs"]:
        folder.mkdir(parents=True, exist_ok=True)
    for name in ["videos.csv", "statements.csv"]:
        target = METADATA / name
        source = TEMPLATES / name
        if not target.exists():
            if source.exists():
                shutil.copy2(source, target)
            else:
                columns = VIDEO_COLUMNS if name == "videos.csv" else STATEMENT_COLUMNS
                pd.DataFrame(columns=columns).to_csv(target, index=False)
    # Creates the original-study 89 participant slots and 3,720 blank frame rows.
    from .study_profile import create_study_templates
    create_study_templates(ROOT)


def _read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        frame = pd.DataFrame(columns=columns)
    for column in columns:
        if column not in frame.columns:
            frame[column] = ""
    return frame


def load_videos() -> pd.DataFrame:
    ensure_project_structure()
    return _read_csv(METADATA / "videos.csv", VIDEO_COLUMNS)


def load_statements() -> pd.DataFrame:
    ensure_project_structure()
    return _read_csv(METADATA / "statements.csv", STATEMENT_COLUMNS)


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)

def _concat_nonempty(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    if left.empty:
        return right.copy().reset_index(drop=True)
    if right.empty:
        return left.copy().reset_index(drop=True)
    return pd.concat([left, right], ignore_index=True)

def invalidate_trained_models(reason: str = "Research manifest or features changed") -> None:
    """Remove saved model bundles/evaluation summary after project data changes."""
    models_dir = ROOT / "models"
    if models_dir.exists():
        for model_file in models_dir.glob("*.joblib"):
            model_file.unlink(missing_ok=True)
    summary_path = ROOT / "results" / "evaluation_summary.json"
    if summary_path.exists():
        summary_path.unlink()
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "model_invalidation.txt").write_text(reason + "\n", encoding="utf-8")


def register_interview_video(
    *, interview_id: str, video_id: str, cohort: str, source_type: str,
    source_url: str, rights_status: str, ethics_status: str,
    original_filename: str = "", content: bytes | None = None,
    source_file_path: str | Path | None = None, retrieval_date: str = "",
    audio_visual_processing_authorized: bool = False,
    audio_visual_authorization_reference: str = "",
) -> dict:
    """Save a local video and register its metadata. Video bytes stay on disk."""
    ensure_project_structure()
    interview_id = str(interview_id).strip()
    video_id = str(video_id).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", interview_id):
        raise ProjectWorkflowError("interview_id must use 1-80 letters, numbers, dots, underscores or hyphens.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", video_id):
        raise ProjectWorkflowError("video_id must use 1-80 letters, numbers, dots, underscores or hyphens.")
    source_path = None
    if source_file_path:
        source_path = Path(source_file_path).expanduser().resolve()
        if not source_path.is_file():
            raise ProjectWorkflowError(f"The selected local video path does not exist: {source_path}")
        if not original_filename:
            original_filename = source_path.name
    if not content and source_path is None:
        raise ProjectWorkflowError("Choose a video using the uploader or enter an existing local video path.")
    if content is not None and not content:
        raise ProjectWorkflowError("The uploaded video file is empty.")
    suffix = Path(original_filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}:
        raise ProjectWorkflowError("Unsupported video extension. Use MP4, MOV, AVI, MKV, M4V or WEBM.")
    videos = load_videos()
    if (videos["interview_id"].astype(str) == interview_id).any():
        raise ProjectWorkflowError(f"Interview ID '{interview_id}' is already registered. Use a new ID or manage the existing record first.")
    if (videos["video_id"].astype(str) == video_id).any():
        raise ProjectWorkflowError(f"Video ID '{video_id}' is already registered.")

    interview_dir = RAW_VIDEOS / interview_id
    interview_dir.mkdir(parents=True, exist_ok=True)
    target = interview_dir / f"{video_id}{suffix}"
    if source_path is not None:
        shutil.copy2(source_path, target)
    else:
        target.write_bytes(content)
    try:
        relative_path = target.relative_to(ROOT).as_posix()
    except ValueError:
        relative_path = str(target)
    duration_seconds = ""
    try:
        import cv2
        capture = cv2.VideoCapture(str(target))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps > 0 and frame_count > 0:
            duration_seconds = f"{frame_count / fps:.3f}"
        capture.release()
    except Exception:
        duration_seconds = ""
    row = {
        "video_id": video_id,
        "interview_id": interview_id,
        "cohort": str(cohort).strip(),
        "source_type": str(source_type).strip(),
        "source_url": str(source_url).strip(),
        "retrieval_date": str(retrieval_date).strip(),
        "local_video_path": relative_path,
        "duration_seconds": duration_seconds,
        "rights_status": str(rights_status).strip().lower(),
        "ethics_status": str(ethics_status).strip().lower(),
        "processing_status": "registered_not_processed",
        "audio_visual_processing_authorized": "true" if audio_visual_processing_authorized else "false",
        "audio_visual_authorization_reference": str(audio_visual_authorization_reference).strip(),
    }
    videos = pd.concat([videos, pd.DataFrame([row])], ignore_index=True)
    _write_csv_atomic(videos[VIDEO_COLUMNS], METADATA / "videos.csv")
    return row


def save_model_prediction(statement_id: str, result: dict) -> dict:
    """Append model outputs to a separate table; never alter evidence adjudication labels."""
    ensure_project_structure()
    path = PROCESSED / "model_predictions.csv"
    cols = ["statement_id", "predicted_class", "predicted_class_display", "model_type", "abstain", "prediction_warning", "model_variant", "model_name", "scores_uncalibrated_json", "prediction_timestamp_utc", "interpretation"]
    if path.exists():
        try:
            records = pd.read_csv(path, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            records = pd.DataFrame(columns=cols)
    else:
        records = pd.DataFrame(columns=cols)
    # Backward-compatible migration when appending to pre-v0.7 prediction logs.
    for column in cols:
        if column not in records.columns:
            records[column] = ""
    from datetime import datetime, timezone
    row = {"statement_id": str(statement_id), "predicted_class": str(result.get("predicted_class", "")), "predicted_class_display": str(result.get("predicted_class_display", "")), "model_type": str(result.get("model_type", "")), "abstain": str(bool(result.get("abstain", False))).lower(), "prediction_warning": str(result.get("prediction_warning", "")), "model_variant": str(result.get("model_variant", "")), "model_name": str(result.get("model_name", "")), "scores_uncalibrated_json": json.dumps(result.get("model_scores_uncalibrated"), sort_keys=True), "prediction_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "interpretation": str(result.get("interpretation", ""))}
    records = pd.concat([records, pd.DataFrame([row])], ignore_index=True)
    _write_csv_atomic(records[cols], path)
    return row


def save_evidence_adjudication(edited: pd.DataFrame) -> pd.DataFrame:
    """Persist evidence provenance and adjudication decisions separately from model outputs."""
    ensure_project_structure()
    statements = load_statements()
    if statements.empty:
        raise ProjectWorkflowError("There are no statements to adjudicate.")
    frame = edited.copy().fillna("")
    required = ["statement_id", "label", "annotation_status", "evidence_id", "evidence_source", "evidence_justification", "reviewer_decision", "reviewer_id", "adjudicated_at", "include_for_training"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ProjectWorkflowError(f"Adjudication editor is missing columns: {missing}")
    frame["statement_id"] = frame.statement_id.astype(str).str.strip()
    if frame.statement_id.duplicated().any():
        raise ProjectWorkflowError("Statement IDs must be unique in the adjudication workspace.")
    known = set(statements.statement_id.astype(str))
    unknown = sorted(set(frame.statement_id) - known)
    if unknown:
        raise ProjectWorkflowError(f"Unknown statement IDs: {unknown}")
    valid = {"verified_truth", "verified_falsehood", "indeterminate"}
    invalid = sorted(set(frame.label.astype(str)) - valid)
    if invalid:
        raise ProjectWorkflowError(f"Unsupported evidence labels: {invalid}")
    from datetime import datetime, timezone
    for idx, row in frame.iterrows():
        sid = row["statement_id"]
        if str(row.get("annotation_status", "")).lower() == "adjudicated":
            if not str(row.get("adjudicated_at", "")).strip():
                frame.at[idx, "adjudicated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if not str(row.get("evidence_id", "")).strip() or not str(row.get("evidence_source", "")).strip() or not str(row.get("evidence_justification", "")).strip() or not str(row.get("reviewer_decision", "")).strip():
                raise ProjectWorkflowError(f"Adjudicated statement {sid} requires evidence ID, evidence source, justification and reviewer decision.")
    updates = frame.set_index("statement_id")
    result = statements.copy().set_index("statement_id")
    for col in required:
        if col == "statement_id":
            continue
        if col not in result.columns:
            result[col] = ""
        result.loc[updates.index, col] = updates[col].astype(str)
    result = result.reset_index()
    for col in STATEMENT_COLUMNS:
        if col not in result.columns:
            result[col] = ""
    _write_csv_atomic(result[STATEMENT_COLUMNS], METADATA / "statements.csv")
    invalidate_trained_models("Evidence labels or adjudication records changed; retrain models before prediction.")
    return result



def load_reviewer_annotations() -> pd.DataFrame:
    """Load the append-only independent reviewer annotation history."""
    ensure_project_structure()
    return _read_csv(PROCESSED / "reviewer_annotations.csv", REVIEWER_ANNOTATION_COLUMNS)


def load_adjudication_resolutions() -> pd.DataFrame:
    """Load the append-only disagreement-resolution history."""
    ensure_project_structure()
    return _read_csv(PROCESSED / "adjudication_resolutions.csv", RESOLUTION_COLUMNS)


def save_reviewer_annotation(
    *, statement_id: str, reviewer_id: str, label: str, evidence_id: str,
    evidence_source: str, evidence_justification: str, reviewer_notes: str = "",
    motive_label: str = "motive_unresolved", motive_justification: str = "",
    motive_evidence_reference: str = "",
) -> dict:
    """Append one independent reviewer rating without overwriting prior ratings."""
    ensure_project_structure()
    sid = str(statement_id).strip()
    rid = str(reviewer_id).strip()
    label = str(label).strip()
    evidence_id = str(evidence_id).strip()
    evidence_source = str(evidence_source).strip()
    evidence_justification = str(evidence_justification).strip()
    if not sid or sid not in set(load_statements().statement_id.astype(str)):
        raise ProjectWorkflowError("Select a valid statement before submitting a reviewer annotation.")
    if not rid:
        raise ProjectWorkflowError("A reviewer ID/profile is required.")
    if label not in VALID_EVIDENCE_LABELS:
        raise ProjectWorkflowError("Reviewer label must be Truth, Falsehood or Indeterminate.")
    motive_label = str(motive_label).strip() or "motive_unresolved"
    motive_justification = str(motive_justification).strip()
    motive_evidence_reference = str(motive_evidence_reference).strip()
    if motive_label not in VALID_MOTIVE_LABELS:
        raise ProjectWorkflowError("Motive label must be Truth, Intentional Lie, Uncertain/non-deliberate falsehood, or Motive unresolved.")
    if motive_label == "truth" and label != "verified_truth":
        raise ProjectWorkflowError("A motive label of Truth requires the factual evidence label verified_truth.")
    if motive_label in {"intentional_lie", "uncertain_unintentional_falsehood"} and label != "verified_falsehood":
        raise ProjectWorkflowError("Intentional Lie and Uncertain/non-deliberate falsehood require a verified_falsehood factual evidence label.")
    if motive_label in {"intentional_lie", "uncertain_unintentional_falsehood"} and not motive_justification:
        raise ProjectWorkflowError("Intentional Lie and Uncertain/non-deliberate falsehood require a written, independent evidence-based motive justification. Do not infer intent from facial or linguistic behaviour alone.")
    if motive_label in {"intentional_lie", "uncertain_unintentional_falsehood"} and not motive_evidence_reference:
        raise ProjectWorkflowError("Intentional Lie and Uncertain/non-deliberate falsehood require a separate source/reference supporting the motive assessment, not only the factual-falsity evidence.")
    if not evidence_id or not evidence_source or not evidence_justification:
        raise ProjectWorkflowError("Each independent rating requires an evidence ID, evidence source and justification.")
    from datetime import datetime, timezone
    import uuid
    row = {
        "annotation_id": uuid.uuid4().hex,
        "statement_id": sid,
        "reviewer_id": rid,
        "label": label,
        "evidence_id": evidence_id,
        "evidence_source": evidence_source,
        "evidence_justification": evidence_justification,
        "reviewer_notes": str(reviewer_notes).strip(),
        "motive_label": motive_label,
        "motive_justification": motive_justification,
        "motive_evidence_reference": motive_evidence_reference,
        "annotation_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = PROCESSED / "reviewer_annotations.csv"
    current = load_reviewer_annotations()
    current = pd.concat([current, pd.DataFrame([row])], ignore_index=True)
    _write_csv_atomic(current[REVIEWER_ANNOTATION_COLUMNS], path)
    # A new rating can change agreement and the latest annotation for this reviewer.
    invalidate_trained_models("Independent reviewer annotations changed; recompute reliability and resolve disagreements before retraining.")
    return row


def resolve_statement_adjudication(
    *, statement_id: str, final_label: str, resolution_status: str,
    resolution_method: str, adjudicator_id: str, resolution_rationale: str,
    evidence_id: str, evidence_source: str,
    include_for_binary_training: bool = False,
    include_for_multiclass_training: bool = False,
    final_motive_label: str = "motive_unresolved",
    motive_resolution_method: str = "",
    motive_resolution_rationale: str = "",
    motive_evidence_reference: str = "",
    include_for_m2rf_training: bool = False,
) -> dict:
    """Resolve a statement after at least two distinct independent reviewers.

    Unresolved statements remain non-adjudicated and are excluded from both
    training tracks. A resolved Indeterminate record can enter only the
    explicitly selected three-class dataset, never the binary dataset.
    """
    ensure_project_structure()
    sid = str(statement_id).strip()
    statements = load_statements()
    found = statements.loc[statements.statement_id.astype(str) == sid]
    if len(found) != 1:
        raise ProjectWorkflowError("The selected statement does not exist or is not unique.")
    annotations = load_reviewer_annotations()
    from src.reliability import latest_ratings
    latest = latest_ratings(annotations)
    latest = latest.loc[latest.statement_id.astype(str) == sid] if not latest.empty else latest
    reviewer_count = int(latest.reviewer_id.nunique()) if not latest.empty else 0
    reviewer_motive_labels = latest.set_index("reviewer_id").motive_label.to_dict() if not latest.empty and "motive_label" in latest.columns else {}
    motive_refs = latest.set_index("reviewer_id").get("motive_evidence_reference", pd.Series(dtype=str)).to_dict() if not latest.empty else {}
    motive_justifications = latest.set_index("reviewer_id").get("motive_justification", pd.Series(dtype=str)).to_dict() if not latest.empty else {}
    motive_reviewer_count = sum(
        1 for reviewer, value in reviewer_motive_labels.items()
        if value in M2RF_MOTIVE_LABELS
        and (value == "truth" or (str(motive_refs.get(reviewer, "")).strip() and str(motive_justifications.get(reviewer, "")).strip()))
    )
    if reviewer_count < 2:
        raise ProjectWorkflowError("At least two distinct independent reviewers must submit ratings before disagreement resolution.")
    final_label = str(final_label).strip()
    resolution_status = str(resolution_status).strip().lower()
    resolution_method = str(resolution_method).strip()
    adjudicator_id = str(adjudicator_id).strip()
    resolution_rationale = str(resolution_rationale).strip()
    evidence_id = str(evidence_id).strip()
    evidence_source = str(evidence_source).strip()
    if resolution_status not in {"resolved", "unresolved"}:
        raise ProjectWorkflowError("Resolution status must be resolved or unresolved.")
    if final_label not in VALID_EVIDENCE_LABELS:
        raise ProjectWorkflowError("The final label must be Truth, Falsehood or Indeterminate.")
    final_motive_label = str(final_motive_label).strip() or "motive_unresolved"
    motive_resolution_method = str(motive_resolution_method).strip()
    motive_resolution_rationale = str(motive_resolution_rationale).strip()
    motive_evidence_reference = str(motive_evidence_reference).strip()
    if final_motive_label not in VALID_MOTIVE_LABELS:
        raise ProjectWorkflowError("The final motive label is not recognised.")
    if final_motive_label == "truth" and final_label != "verified_truth":
        raise ProjectWorkflowError("Final motive Truth requires the factual evidence status verified_truth.")
    if final_motive_label in {"intentional_lie", "uncertain_unintentional_falsehood"} and final_label != "verified_falsehood":
        raise ProjectWorkflowError("Final Intentional Lie or Uncertain requires the factual evidence status verified_falsehood.")
    if include_for_m2rf_training and (final_motive_label not in M2RF_MOTIVE_LABELS or resolution_status != "resolved"):
        raise ProjectWorkflowError("Only resolved Truth, Intentional Lie or Uncertain/non-deliberate falsehood labels can enter M2RF training.")
    if include_for_m2rf_training and (not motive_resolution_method or not motive_resolution_rationale):
        raise ProjectWorkflowError("M2RF training requires a documented motive-resolution method and evidence-based rationale.")
    if include_for_m2rf_training and final_motive_label in {"intentional_lie", "uncertain_unintentional_falsehood"} and not motive_evidence_reference:
        raise ProjectWorkflowError("M2RF Intentional Lie/Uncertain cases require a separate final motive-evidence source/reference.")
    if include_for_m2rf_training and motive_reviewer_count < 2:
        raise ProjectWorkflowError("M2RF training requires at least two distinct reviewers to provide a resolved motive assessment. Motive-unresolved ratings do not count.")
    if not all([resolution_method, adjudicator_id, resolution_rationale, evidence_id, evidence_source]):
        raise ProjectWorkflowError("Resolution method, adjudicator ID, rationale, evidence ID and evidence source are required.")
    if resolution_status == "unresolved":
        if final_label != "indeterminate" or include_for_binary_training or include_for_multiclass_training:
            raise ProjectWorkflowError("Unresolved statements must remain Indeterminate and cannot be included in model training.")
    else:
        if include_for_binary_training and final_label == "indeterminate":
            raise ProjectWorkflowError("Indeterminate statements cannot be included in binary Truth/Falsehood training.")
        if final_label == "indeterminate":
            include_for_binary_training = False
    from datetime import datetime, timezone
    import uuid
    reviewer_labels = latest.set_index("reviewer_id").label.to_dict()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = {
        "resolution_id": uuid.uuid4().hex,
        "statement_id": sid,
        "final_label": final_label,
        "resolution_status": resolution_status,
        "resolution_method": resolution_method,
        "adjudicator_id": adjudicator_id,
        "resolution_rationale": resolution_rationale,
        "evidence_id": evidence_id,
        "evidence_source": evidence_source,
        "include_for_binary_training": str(bool(include_for_binary_training)).lower(),
        "include_for_multiclass_training": str(bool(include_for_multiclass_training)).lower(),
        "reviewer_count": str(reviewer_count),
        "reviewer_labels_json": json.dumps(reviewer_labels, sort_keys=True),
        "final_motive_label": final_motive_label,
        "final_motive_evidence_reference": motive_evidence_reference,
        "motive_resolution_method": motive_resolution_method,
        "motive_resolution_rationale": motive_resolution_rationale,
        "include_for_m2rf_training": str(bool(include_for_m2rf_training and resolution_status == "resolved")).lower(),
        "motive_reviewer_count": str(motive_reviewer_count),
        "reviewer_motive_labels_json": json.dumps(reviewer_motive_labels, sort_keys=True),
        "resolved_at_utc": timestamp,
    }
    resolution_path = PROCESSED / "adjudication_resolutions.csv"
    resolutions = load_adjudication_resolutions()
    resolutions = pd.concat([resolutions, pd.DataFrame([row])], ignore_index=True)
    _write_csv_atomic(resolutions[RESOLUTION_COLUMNS], resolution_path)

    # Update the current statement manifest but retain the full decision history above.
    idx = statements.index[statements.statement_id.astype(str) == sid][0]
    statements.at[idx, "label"] = final_label
    statements.at[idx, "annotation_status"] = "adjudicated" if resolution_status == "resolved" else "annotated"
    statements.at[idx, "evidence_id"] = evidence_id
    statements.at[idx, "evidence_source"] = evidence_source
    statements.at[idx, "evidence_justification"] = resolution_rationale
    statements.at[idx, "reviewer_decision"] = resolution_method
    statements.at[idx, "adjudicated_at"] = timestamp if resolution_status == "resolved" else ""
    statements.at[idx, "include_for_training"] = str(bool(include_for_binary_training)).lower()
    statements.at[idx, "include_for_multiclass_training"] = str(bool(include_for_multiclass_training and resolution_status == "resolved")).lower()
    statements.at[idx, "final_adjudication_status"] = resolution_status
    statements.at[idx, "adjudicator_id"] = adjudicator_id
    statements.at[idx, "resolution_method"] = resolution_method
    statements.at[idx, "resolution_rationale"] = resolution_rationale
    statements.at[idx, "resolved_at_utc"] = timestamp
    statements.at[idx, "reviewer_count"] = str(reviewer_count)
    statements.at[idx, "motive_label"] = final_motive_label
    statements.at[idx, "motive_evidence_reference"] = motive_evidence_reference
    statements.at[idx, "motive_adjudication_status"] = resolution_status if final_motive_label != "motive_unresolved" else "unresolved"
    statements.at[idx, "motive_adjudicator_id"] = adjudicator_id if final_motive_label != "motive_unresolved" else ""
    statements.at[idx, "motive_resolution_method"] = motive_resolution_method
    statements.at[idx, "motive_resolution_rationale"] = motive_resolution_rationale
    statements.at[idx, "motive_resolved_at_utc"] = timestamp if final_motive_label != "motive_unresolved" and resolution_status == "resolved" else ""
    statements.at[idx, "motive_reviewer_count"] = str(motive_reviewer_count)
    statements.at[idx, "include_for_m2rf_training"] = str(bool(include_for_m2rf_training and resolution_status == "resolved")).lower()
    _write_csv_atomic(statements[STATEMENT_COLUMNS], METADATA / "statements.csv")
    invalidate_trained_models("Multi-reviewer adjudication outcome changed; retrain all models before prediction.")
    return row

def resolve_video_path(value: str) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (ROOT / path).resolve()


def statements_for_interview(interview_id: str) -> pd.DataFrame:
    frame = load_statements()
    return frame.loc[frame["interview_id"].astype(str) == str(interview_id)].copy()


def save_interview_statements(interview_id: str, video_record: dict, edited: pd.DataFrame) -> pd.DataFrame:
    """Save researcher-reviewed statement segments for one interview.

    Draft/pending records are allowed here; training later filters to adjudicated,
    evidence-supported, explicitly selected rows.
    """
    ensure_project_structure()
    frame = edited.copy()
    for column in STATEMENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    frame = frame[STATEMENT_COLUMNS].copy()
    frame = frame.where(pd.notna(frame), "")
    frame["statement_id"] = frame["statement_id"].astype(str).str.strip()
    frame = frame[~frame["statement_id"].str.lower().isin(["", "nan", "none"])] .copy()
    if frame.empty:
        raise ProjectWorkflowError("No statement rows were entered. Add at least one statement_id before saving.")
    frame["statement_id"] = frame["statement_id"].astype(str).str.strip()
    if frame["statement_id"].duplicated().any():
        raise ProjectWorkflowError("Statement IDs must be unique within the interview.")
    for column, value in {
        "interview_id": interview_id,
        "video_id": video_record["video_id"],
        "cohort": video_record["cohort"],
    }.items():
        frame[column] = value
    frame["speaker_id"] = frame["speaker_id"].astype(str).str.strip().replace({"nan": "", "None": ""})
    frame["transcript"] = frame["transcript"].astype(str).replace({"nan": "", "None": ""})
    frame["language"] = frame["language"].astype(str).str.strip().replace({"": "English", "nan": "English", "None": "English"})
    frame["label"] = frame["label"].astype(str).str.strip().replace({"": "indeterminate", "nan": "indeterminate", "None": "indeterminate"})
    frame["annotation_status"] = frame["annotation_status"].astype(str).str.strip().replace({"": "pending", "nan": "pending", "None": "pending"})
    frame["evidence_id"] = frame["evidence_id"].astype(str).str.strip().replace({"nan": "", "None": ""})
    frame["include_for_training"] = frame["include_for_training"].astype(str).str.lower().isin(["true", "1", "yes"])
    frame["face_speaker_reviewed"] = frame["face_speaker_reviewed"].astype(str).str.lower().isin(["true", "1", "yes"])
    frame["face_speaker_review_notes"] = frame["face_speaker_review_notes"].astype(str).replace({"nan": "", "None": ""})

    starts = pd.to_numeric(frame["statement_start_seconds"], errors="coerce")
    ends = pd.to_numeric(frame["statement_end_seconds"], errors="coerce")
    if starts.isna().any() or ends.isna().any() or (starts < 0).any() or (ends <= starts).any():
        raise ProjectWorkflowError("Every saved statement requires numeric timestamps, with end time greater than start time.")
    if (frame["speaker_id"] == "").any():
        raise ProjectWorkflowError("Every statement requires a pseudonymous speaker_id.")
    if (frame["transcript"].str.strip() == "").any():
        raise ProjectWorkflowError("Every saved statement requires a transcript. Draft records can have pending evidence labels, but not an empty transcript.")
    video_duration = pd.to_numeric(pd.Series([video_record.get("duration_seconds", "")]), errors="coerce").iloc[0]
    if pd.notna(video_duration) and (ends > float(video_duration) + 0.05).any():
        raise ProjectWorkflowError("One or more statement end times exceed the registered video duration.")

    existing_all = load_statements()
    old_interview = existing_all.loc[existing_all["interview_id"].astype(str) == str(interview_id)].copy()
    # Preserve adjudication provenance when the interview segment editor is saved.
    if not old_interview.empty:
        old_by_id = old_interview.set_index(old_interview.statement_id.astype(str))
        for col in ["evidence_source", "evidence_justification", "reviewer_decision", "reviewer_id", "adjudicated_at", "include_for_multiclass_training", "final_adjudication_status", "adjudicator_id", "resolution_method", "resolution_rationale", "resolved_at_utc", "reviewer_count", "participant_id", "motive_label", "motive_adjudication_status", "motive_adjudicator_id", "motive_resolution_method", "motive_resolution_rationale", "motive_evidence_reference", "motive_resolved_at_utc", "motive_reviewer_count", "include_for_m2rf_training"]:
            if col in frame.columns:
                for idx, sid in frame.statement_id.astype(str).items():
                    current_value = str(frame.at[idx, col]).strip()
                    if not current_value and sid in old_by_id.index:
                        frame.at[idx, col] = old_by_id.loc[sid].get(col, "")
    prior_ids = set(old_interview.statement_id.astype(str))
    current_ids = set(frame.statement_id.astype(str))
    removed_ids = prior_ids - current_ids
    invalidate_au = set(removed_ids)
    invalidate_liwc = set(removed_ids)

    if not old_interview.empty:
        old_lookup = old_interview.set_index(old_interview.statement_id.astype(str), drop=False)
        for row in frame.itertuples(index=False):
            sid = str(row.statement_id)
            if sid not in old_lookup.index:
                continue
            old = old_lookup.loc[sid]
            old_speaker = str(old.get("speaker_id", ""))
            old_transcript = str(old.get("transcript", ""))
            old_video = str(old.get("video_id", ""))
            old_start = pd.to_numeric(pd.Series([old.get("statement_start_seconds")]), errors="coerce").iloc[0]
            old_end = pd.to_numeric(pd.Series([old.get("statement_end_seconds")]), errors="coerce").iloc[0]
            old_review = str(old.get("face_speaker_reviewed", "")).strip().lower() in {"true", "1", "yes"}
            new_start = float(row.statement_start_seconds)
            new_end = float(row.statement_end_seconds)
            new_review = bool(row.face_speaker_reviewed)
            if old_speaker != str(row.speaker_id):
                invalidate_au.add(sid)
                invalidate_liwc.add(sid)
            if (
                old_video != str(row.video_id)
                or pd.isna(old_start) or float(old_start) != new_start
                or pd.isna(old_end) or float(old_end) != new_end
                or old_review != new_review
            ):
                invalidate_au.add(sid)
            if old_transcript != str(row.transcript):
                invalidate_liwc.add(sid)

    existing = existing_all.loc[existing_all["interview_id"].astype(str) != str(interview_id)].copy()
    combined = _concat_nonempty(existing, frame)
    if combined["statement_id"].astype(str).duplicated().any():
        raise ProjectWorkflowError("Statement IDs must be unique across the entire project, not only within an interview.")
    _write_csv_atomic(combined[STATEMENT_COLUMNS], METADATA / "statements.csv")

    # Invalidate only the affected modality. A timestamp/review change makes AU
    # values stale; a transcript change makes LIWC values stale; speaker changes
    # or deletion invalidate both. Rebuild the outer-joined feature table.
    for source_name, invalidated in [
        ("au_features.csv", invalidate_au),
        ("liwc_features.csv", invalidate_liwc),
    ]:
        feature_path = PROCESSED / source_name
        if invalidated and feature_path.exists():
            feature_df = pd.read_csv(feature_path, dtype={"statement_id": str, "speaker_id": str})
            feature_df = feature_df.loc[~feature_df.statement_id.astype(str).isin(invalidated)]
            _write_csv_atomic(feature_df, feature_path)

    audit_path = PROCESSED / "au_extraction_audit.csv"
    if invalidate_au and audit_path.exists():
        audit_df = pd.read_csv(audit_path, dtype=str)
        if "statement_id" in audit_df.columns:
            audit_df = audit_df.loc[~audit_df.statement_id.astype(str).isin(invalidate_au)]
            _write_csv_atomic(audit_df, audit_path)

    au_path = PROCESSED / "au_features.csv"
    liwc_path = PROCESSED / "liwc_features.csv"
    if au_path.exists() or liwc_path.exists():
        merge_feature_sources()
    else:
        combined_features_path = PROCESSED / "features.csv"
        if combined_features_path.exists() and (invalidate_au or invalidate_liwc):
            feature_df = pd.read_csv(combined_features_path, dtype={"statement_id": str, "speaker_id": str})
            feature_df = feature_df.loc[~feature_df.statement_id.astype(str).isin(invalidate_au | invalidate_liwc)]
            _write_csv_atomic(feature_df, combined_features_path)
    invalidate_trained_models("Statement manifest was saved or revised; retrain models before prediction.")
    return frame


def extract_interview_aus(
    interview_id: str,
    sample_interval: float = 0.05,
    progress_callback: Callable[[int, int, str], None] | None = None,
    detector=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract statement-level AU summaries for one rights/ethics-cleared interview.

    Statements may still be awaiting evidence adjudication: feature extraction is
    separate from the truth/falsehood annotation process.
    """
    config = load_config()
    videos = load_videos()
    video_rows = videos.loc[videos.interview_id.astype(str) == str(interview_id)]
    if len(video_rows) != 1:
        raise ProjectWorkflowError(f"Expected exactly one registered video for interview '{interview_id}', found {len(video_rows)}.")
    video = video_rows.iloc[0].to_dict()
    rights = str(video.get("rights_status", "")).strip().lower()
    ethics = str(video.get("ethics_status", "")).strip().lower()
    if rights not in APPROVED_RIGHTS:
        raise ProjectWorkflowError(f"Video rights status is '{rights or 'blank'}'. AU extraction requires approved, permitted, licensed or public_domain status after human review.")
    if ethics not in APPROVED_ETHICS:
        raise ProjectWorkflowError(f"Ethics status is '{ethics or 'blank'}'. AU extraction requires approved or waived status.")

    statements = statements_for_interview(interview_id)
    if statements.empty:
        raise ProjectWorkflowError("No statement segments have been saved for this interview.")
    if (statements.video_id.astype(str) != str(video["video_id"])).any():
        raise ProjectWorkflowError("One or more statement video_id values do not match the registered interview video. Re-save the statement segments from the Interview Workspace.")
    video_path = resolve_video_path(video["local_video_path"])
    if not video_path.is_file():
        raise ProjectWorkflowError(f"Registered local video file cannot be found: {video_path}")

    results: list[dict] = []
    audit: list[dict] = []
    frame_observation_rows: list[dict] = []
    participant_map = {}
    participant_path = METADATA / "participants.csv"
    if participant_path.exists():
        try:
            participant_register = pd.read_csv(participant_path, dtype=str, keep_default_na=False)
            if {"participant_id", "speaker_id"}.issubset(participant_register.columns):
                if "registration_status" in participant_register.columns:
                    participant_register = participant_register.loc[participant_register.registration_status.astype(str).str.lower().isin(["registered", "active", "enrolled"])]
                participant_register = participant_register.loc[
                    participant_register.speaker_id.astype(str).str.strip().ne("")
                    & participant_register.participant_id.astype(str).str.strip().ne("")
                ]
                conflicts = participant_register.groupby("speaker_id").participant_id.nunique()
                if (conflicts > 1).any():
                    raise ProjectWorkflowError("The participant register maps a speaker_id to more than one participant_id. Resolve the participant mapping before FACS extraction.")
                participant_map = dict(zip(participant_register.speaker_id.astype(str), participant_register.participant_id.astype(str)))
        except Exception:
            participant_map = {}
    total = len(statements)
    for index, row in enumerate(statements.itertuples(index=False), start=1):
        sid = str(row.statement_id)
        if progress_callback:
            progress_callback(index - 1, total, sid)
        reviewed_value = str(getattr(row, "face_speaker_reviewed", "")).strip().lower()
        speaker_face_reviewed = reviewed_value in {"true", "1", "yes"}
        if not speaker_face_reviewed:
            values = {
                "valid_frame_count": 0, "sampled_frame_count": 0,
                "decoded_frame_count": 0, "multiple_face_frame_count": 0,
                "no_face_frame_count": 0, "invalid_au_frame_count": 0,
                "valid_frame_fraction": 0.0,
            }
            status = "awaiting_manual_face_speaker_review"
        else:
            values = extract_statement_aus(
                video_path,
                float(row.statement_start_seconds),
                float(row.statement_end_seconds),
                sample_interval=sample_interval,
                detector=detector,
            )
            status = "partial_manual_au_required" if values.get("unsupported_au_columns") else "complete"
        min_fraction = float(config.get("minimum_face_valid_fraction", 0.25))
        fraction = float(values.get("valid_frame_fraction", 0.0))
        if status in {"complete", "partial_manual_au_required"} and (fraction < min_fraction or int(values.get("valid_frame_count", 0)) == 0):
            status = "below_minimum_face_valid_fraction"
        feature_values = {name: values.get(name, np.nan) for name in config["au_features"]}
        # Avoid treating a few ambiguous frames or unreviewed faces as valid measurements.
        if status not in {"complete", "partial_manual_au_required"}:
            feature_values = {name: np.nan for name in config["au_features"]}
        results.append({"statement_id": sid, "speaker_id": str(row.speaker_id), **feature_values})
        participant_id = str(getattr(row, "participant_id", "") or participant_map.get(str(row.speaker_id), "")).strip()
        if participant_id:
            for observation in values.get("frame_observations", []):
                frame_observation_rows.append({
                    "observation_id": f"{video['video_id']}_{sid}_{int(observation['frame_index']):06d}",
                    "participant_id": participant_id,
                    "speaker_id": str(row.speaker_id),
                    "interview_id": str(interview_id),
                    "video_id": str(video["video_id"]),
                    "statement_id": sid,
                    **observation,
                })
        audit.append({
            "statement_id": sid,
            "speaker_id": str(row.speaker_id),
            "interview_id": str(interview_id),
            "video_id": str(video["video_id"]),
            "sampled_frame_count": int(values.get("sampled_frame_count", 0)),
            "decoded_frame_count": int(values.get("decoded_frame_count", 0)),
            "valid_frame_count": int(values.get("valid_frame_count", 0)),
            "multiple_face_frame_count": int(values.get("multiple_face_frame_count", 0)),
            "no_face_frame_count": int(values.get("no_face_frame_count", 0)),
            "invalid_au_frame_count": int(values.get("invalid_au_frame_count", 0)),
            "valid_frame_fraction": fraction,
            "au_extraction_status": status,
            "unsupported_au_columns": ",".join(values.get("unsupported_au_columns", [])),
            "manual_speaker_face_reviewed": speaker_face_reviewed,
            "participant_mapping_available": bool(participant_id),
            "frame_observations_stored": int(len(values.get("frame_observations", []))) if participant_id else 0,
            "note": (
                "Single-face frame filtering is not speaker identification. Human review is required to establish whether the visible face corresponds to the statement speaker. "
                + ("AU45 is not emitted by the installed Py-Feat Detectorv2 schema and must be manually/external coded before 17-AU training. " if "AU45" in values.get("unsupported_au_columns", []) else "")
                + "Frame observations are not stored without a stable participant_id."
            ),
        })
        if progress_callback:
            progress_callback(index, total, sid)

    au_frame = pd.DataFrame(results, columns=KEYS + list(config["au_features"]))
    audit_frame = pd.DataFrame(audit)
    # Keep frame-level source observations separately from statement-level model rows.
    if frame_observation_rows:
        frame_path = PROCESSED / "frame_observations.csv"
        existing_frames = pd.read_csv(frame_path, dtype=str, keep_default_na=False) if frame_path.exists() else pd.DataFrame()
        if not existing_frames.empty and "video_id" in existing_frames.columns:
            existing_frames = existing_frames.loc[existing_frames.video_id.astype(str) != str(video["video_id"])]
        combined_frames = pd.concat([existing_frames, pd.DataFrame(frame_observation_rows)], ignore_index=True)
        _write_csv_atomic(combined_frames, frame_path)
    return au_frame, audit_frame




def save_face_speaker_review(interview_id: str, review: pd.DataFrame, reviewer: str = "") -> pd.DataFrame:
    """Persist researcher-confirmed face-track to anonymous speaker links.

    A confirmed mapping is a human-reviewed within-video correspondence; it is
    not face recognition and must not be used to link a person across videos.
    """
    from .av_speaker_matching import AVMatchingError

    required = {"speaker_id", "face_track_id", "review_status"}
    missing = required - set(review.columns)
    if missing:
        raise ProjectWorkflowError(f"Face-speaker review is missing columns: {sorted(missing)}")
    frame = review.copy()
    frame = frame.loc[frame.speaker_id.astype(str).str.strip().ne("") & frame.face_track_id.astype(str).str.strip().ne("")].copy()
    frame["review_status"] = frame.review_status.astype(str).str.lower()
    if not frame.review_status.isin(["pending", "confirmed", "rejected"]).all():
        raise ProjectWorkflowError("Face-speaker review_status must be pending, confirmed or rejected.")
    frame["interview_id"] = str(interview_id)
    if "reviewer" not in frame.columns:
        frame["reviewer"] = str(reviewer).strip()
    else:
        frame["reviewer"] = frame.reviewer.astype(str).replace("nan", "").where(frame.reviewer.astype(str).str.strip().ne(""), str(reviewer).strip())
    if "reviewed_at_utc" not in frame.columns:
        from datetime import datetime, timezone
        frame["reviewed_at_utc"] = datetime.now(timezone.utc).isoformat()
    if ((frame.review_status == "confirmed") & (frame.reviewer.astype(str).str.strip() == "")).any():
        raise ProjectWorkflowError("A reviewer identifier is required before a face-speaker mapping can be confirmed.")
    if frame.duplicated(["speaker_id", "face_track_id"]).any():
        raise ProjectWorkflowError("Duplicate speaker/face-track pairs exist in the review table.")
    review_dir = PROCESSED / "audiovisual" / str(interview_id)
    review_dir.mkdir(parents=True, exist_ok=True)
    path = review_dir / "face_speaker_review.csv"
    old_review = pd.read_csv(path, dtype=str).fillna("") if path.exists() else pd.DataFrame()
    old_confirmed = set()
    if not old_review.empty and {"speaker_id", "face_track_id", "review_status"}.issubset(old_review.columns):
        old_confirmed = set(
            (str(x.speaker_id), str(x.face_track_id))
            for x in old_review.loc[old_review.review_status.astype(str).str.lower() == "confirmed"].itertuples(index=False)
        )
    new_confirmed = set(
        (str(x.speaker_id), str(x.face_track_id))
        for x in frame.loc[frame.review_status == "confirmed"].itertuples(index=False)
    )
    changed_pairs = old_confirmed.symmetric_difference(new_confirmed)
    frame.to_csv(path, index=False)

    statements = statements_for_interview(interview_id)
    affected_speakers = {speaker for speaker, _ in changed_pairs}
    if affected_speakers and not statements.empty:
        affected_ids = set(statements.loc[statements.speaker_id.astype(str).isin(affected_speakers), "statement_id"].astype(str))
        au_path = PROCESSED / "au_features.csv"
        if au_path.exists():
            old_au = pd.read_csv(au_path, dtype={"statement_id": str, "speaker_id": str})
            old_au = old_au.loc[~old_au.statement_id.astype(str).isin(affected_ids)]
            _write_csv_atomic(old_au, au_path)
        audit_path = PROCESSED / "au_extraction_audit.csv"
        if audit_path.exists():
            audit = pd.read_csv(audit_path, dtype=str)
            audit = audit.loc[~audit.statement_id.astype(str).isin(affected_ids)]
            _write_csv_atomic(audit, audit_path)
        if (PROCESSED / "liwc_features.csv").exists() or au_path.exists():
            merge_feature_sources()

    confirmed_speakers = set(frame.loc[frame.review_status == "confirmed", "speaker_id"].astype(str))
    if not statements.empty:
        statements["face_speaker_reviewed"] = statements.speaker_id.astype(str).isin(confirmed_speakers)
        statements["face_speaker_review_notes"] = statements.apply(
            lambda row: "Human confirmed an audiovisual face-track correspondence for this speaker; track-level review file retained."
            if str(row.speaker_id) in confirmed_speakers else "Audio/video correspondence not yet human-confirmed.", axis=1
        )
        _write_csv_atomic(statements[STATEMENT_COLUMNS], METADATA / "statements.csv")
        invalidate_trained_models("Face/speaker mappings were reviewed; downstream AU features must be revalidated and models retrained.")
    return frame


def aggregate_interview_aus_from_confirmed_face_tracks(
    interview_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate frame-level AU samples for reviewer-confirmed face tracks."""
    config = load_config()
    review_path = PROCESSED / "audiovisual" / str(interview_id) / "face_speaker_review.csv"
    samples_path = PROCESSED / "audiovisual" / str(interview_id) / "face_track_samples.csv"
    frames_path = PROCESSED / "audiovisual" / str(interview_id) / "sampled_video_frames.csv"
    if not review_path.exists() or not samples_path.exists() or not frames_path.exists():
        raise ProjectWorkflowError("Run audiovisual face-track analysis and save a reviewed face-speaker mapping first.")
    review = pd.read_csv(review_path, dtype=str).fillna("")
    confirmed = review.loc[review.review_status.astype(str).str.lower() == "confirmed"]
    samples = pd.read_csv(samples_path)
    frame_index = pd.read_csv(frames_path)
    statements = statements_for_interview(interview_id)
    au_features = list(config["au_features"])
    results, audit = [], []
    for row in statements.to_dict("records"):
        sid, speaker = str(row["statement_id"]), str(row["speaker_id"])
        start, end = float(row["statement_start_seconds"]), float(row["statement_end_seconds"])
        review_tracks = confirmed.loc[confirmed.speaker_id.astype(str) == speaker, "face_track_id"].astype(str).tolist()
        frame_times = frame_index.loc[frame_index.timestamp_seconds.between(start, end, inclusive="both")]
        denominator = int(frame_times.sample_index.nunique())
        matched = samples.loc[
            samples.face_track_id.astype(str).isin(review_tracks)
            & samples.timestamp_seconds.between(start, end, inclusive="both")
        ].copy() if review_tracks else pd.DataFrame()
        unsupported_aus = []
        if not matched.empty:
            for feature in au_features:
                if feature not in matched.columns:
                    matched[feature] = np.nan
            for feature in au_features:
                matched[feature] = pd.to_numeric(matched[feature], errors="coerce")
            required_detected_aus = [feature for feature in au_features if feature != "AU45"]
            unsupported_aus = [feature for feature in au_features if not matched[feature].notna().any()]
            # AU45 can require independent coding when the installed Py-Feat
            # detector does not emit it. Other missing AUs remain a hard error.
            unsupported_other = [feature for feature in unsupported_aus if feature != "AU45"]
            if unsupported_other:
                raise ProjectWorkflowError(f"Confirmed face-track samples are missing required thesis AU columns: {unsupported_other}")
            matched = matched.dropna(subset=required_detected_aus)
            matched = matched.sort_values("timestamp_seconds").drop_duplicates("sample_index", keep="first")
        valid = int(matched.sample_index.nunique()) if not matched.empty else 0
        fraction = valid / denominator if denominator else 0.0
        enough = bool(review_tracks and valid > 0 and fraction >= float(config.get("minimum_face_valid_fraction", 0.25)))
        status = (
            "partial_manual_au_required" if enough and "AU45" in unsupported_aus
            else "complete" if enough
            else "awaiting_confirmed_face_track" if not review_tracks
            else "below_minimum_face_valid_fraction"
        )
        values = matched[au_features].median(axis=0, skipna=True).to_dict() if valid else {name: np.nan for name in au_features}
        if status not in {"complete", "partial_manual_au_required"}:
            values = {name: np.nan for name in au_features}
        results.append({"statement_id": sid, "speaker_id": speaker, **values})
        audit.append({
            "statement_id": sid, "speaker_id": speaker, "interview_id": str(interview_id),
            "sampled_frame_count": denominator, "valid_frame_count": valid,
            "valid_frame_fraction": fraction, "confirmed_face_track_ids": ";".join(review_tracks),
            "au_extraction_status": status,
            "unsupported_au_columns": ",".join(unsupported_aus),
            "note": (
                "AU summaries use only human-confirmed within-video face-track correspondences; automated candidate ranking is not treated as identity proof. "
                + ("AU45 requires independent human FACS or validated external coding before 17-AU model training. " if "AU45" in unsupported_aus else "")
            ),
        })
    return pd.DataFrame(results, columns=KEYS + au_features), pd.DataFrame(audit)

def update_video_audio_visual_authorization(interview_id: str, authorized: bool, reference: str) -> dict:
    """Record the researcher's declaration of consent/ethics scope for AV processing."""
    videos = load_videos()
    mask = videos.interview_id.astype(str) == str(interview_id)
    if mask.sum() != 1:
        raise ProjectWorkflowError(f"Expected one video record for interview '{interview_id}'.")
    videos.loc[mask, "audio_visual_processing_authorized"] = "true" if authorized else "false"
    videos.loc[mask, "audio_visual_authorization_reference"] = str(reference).strip()
    _write_csv_atomic(videos[VIDEO_COLUMNS], METADATA / "videos.csv")
    if not authorized:
        invalidate_trained_models("Audio/visual processing authorisation withdrawn; review extracted data and models before further use.")
    return videos.loc[mask].iloc[0].to_dict()


def update_video_processing_status(interview_id: str, status: str) -> None:
    videos = load_videos()
    mask = videos.interview_id.astype(str) == str(interview_id)
    if not mask.any():
        raise ProjectWorkflowError(f"Interview '{interview_id}' is not registered.")
    videos.loc[mask, "processing_status"] = str(status)
    _write_csv_atomic(videos[VIDEO_COLUMNS], METADATA / "videos.csv")


def _read_feature_source(path: Path, feature_names: list[str], source_name: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=KEYS + feature_names)
    frame = pd.read_csv(path, dtype={"statement_id": str, "speaker_id": str})
    required = KEYS + feature_names
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ProjectWorkflowError(f"{source_name} feature file is missing columns: {missing}")
    if frame[KEYS].isna().any().any() or frame[KEYS].duplicated().any():
        raise ProjectWorkflowError(f"{source_name} feature file contains blank or duplicate statement/speaker keys.")
    return frame[required].copy()


def merge_feature_sources() -> pd.DataFrame:
    """Outer-join AU and LIWC sources; missing modalities remain missing, never zero-filled."""
    cfg = load_config()
    au = _read_feature_source(PROCESSED / "au_features.csv", cfg["au_features"], "AU")
    liwc = _read_feature_source(PROCESSED / "liwc_features.csv", cfg["liwc_features"], "LIWC")
    eff = _read_feature_source(PROCESSED / "efficientnet_features.csv", cfg.get("efficientnet_features", []), "EfficientNet-B0")
    sources = [("AU", au), ("LIWC", liwc), ("EfficientNet-B0", eff)]
    for i, (name_a, frame_a) in enumerate(sources):
        for name_b, frame_b in sources[i+1:]:
            if not frame_a.empty and not frame_b.empty:
                common = frame_a[KEYS].merge(frame_b[KEYS], on="statement_id", how="inner", suffixes=("_a", "_b"), validate="one_to_one")
                mismatch = common.loc[common.speaker_id_a != common.speaker_id_b, "statement_id"].astype(str).tolist()
                if mismatch: raise ProjectWorkflowError(f"{name_a}/{name_b} speaker IDs disagree for statement IDs: {mismatch[:10]}")
    if not au.empty and not liwc.empty:
        common = au[["statement_id", "speaker_id"]].merge(
            liwc[["statement_id", "speaker_id"]], on="statement_id", how="inner",
            suffixes=("_au", "_liwc"), validate="one_to_one",
        )
        mismatch = common.loc[common.speaker_id_au != common.speaker_id_liwc, "statement_id"].astype(str).tolist()
        if mismatch:
            raise ProjectWorkflowError(f"AU/LIWC speaker IDs disagree for statement IDs: {mismatch[:10]}")
    nonempty = [frame for frame in (au, liwc, eff) if not frame.empty]
    merged = pd.DataFrame(columns=KEYS) if not nonempty else nonempty[0]
    for frame in nonempty[1:]: merged = merged.merge(frame, on=KEYS, how="outer", validate="one_to_one")
    all_features = cfg["au_features"] + cfg["liwc_features"] + cfg.get("efficientnet_features", [])
    missing_columns = [column for column in all_features if column not in merged.columns]
    if missing_columns:
        merged = pd.concat([merged, pd.DataFrame(np.nan, index=merged.index, columns=missing_columns)], axis=1)
    ordered = KEYS + all_features
    merged = merged[ordered].sort_values("statement_id").reset_index(drop=True)
    _write_csv_atomic(merged, PROCESSED / "features.csv")
    return merged


def upsert_liwc_features(new_features: pd.DataFrame) -> pd.DataFrame:
    """Replace LIWC rows for supplied statements, then rebuild combined features."""
    cfg = load_config()
    expected = KEYS + list(cfg["liwc_features"])
    missing = [column for column in expected if column not in new_features.columns]
    if missing:
        raise ProjectWorkflowError(f"Imported LIWC features are missing required columns: {missing}")
    source = PROCESSED / "liwc_features.csv"
    existing = _read_feature_source(source, cfg["liwc_features"], "LIWC")
    incoming = new_features[expected].copy()
    if not existing.empty and not incoming.empty:
        overlap = existing[["statement_id", "speaker_id"]].merge(incoming[["statement_id", "speaker_id"]], on="statement_id", suffixes=("_old", "_new"))
        if (overlap.speaker_id_old != overlap.speaker_id_new).any():
            raise ProjectWorkflowError("LIWC import speaker IDs conflict with previously stored rows for the same statement.")
    if incoming[KEYS].duplicated().any():
        raise ProjectWorkflowError("Imported LIWC data contains duplicate statement keys.")
    existing = existing.loc[~existing.statement_id.astype(str).isin(incoming.statement_id.astype(str))]
    combined = _concat_nonempty(existing, incoming)
    _write_csv_atomic(combined, source)
    merged = merge_feature_sources()
    invalidate_trained_models("LIWC statement features were imported or revised; retrain models before prediction.")
    return merged


def upsert_au_features(new_features: pd.DataFrame) -> pd.DataFrame:
    """Replace AU rows for supplied statements, then rebuild combined features."""
    cfg = load_config()
    expected = KEYS + list(cfg["au_features"])
    missing = [column for column in expected if column not in new_features.columns]
    if missing:
        raise ProjectWorkflowError(f"Extracted AU data is missing required columns: {missing}")
    source = PROCESSED / "au_features.csv"
    existing = _read_feature_source(source, cfg["au_features"], "AU")
    incoming = new_features[expected].copy()
    if not existing.empty and not incoming.empty:
        overlap = existing[["statement_id", "speaker_id"]].merge(incoming[["statement_id", "speaker_id"]], on="statement_id", suffixes=("_old", "_new"))
        if (overlap.speaker_id_old != overlap.speaker_id_new).any():
            raise ProjectWorkflowError("AU extraction speaker IDs conflict with previously stored rows for the same statement.")
    if incoming[KEYS].duplicated().any():
        raise ProjectWorkflowError("Extracted AU data contains duplicate statement keys.")
    existing = existing.loc[~existing.statement_id.astype(str).isin(incoming.statement_id.astype(str))]
    combined = _concat_nonempty(existing, incoming)
    _write_csv_atomic(combined, source)
    merged = merge_feature_sources()
    invalidate_trained_models("Facial AU features were extracted or revised; retrain models before prediction.")
    return merged


def upsert_efficientnet_features(new_features: pd.DataFrame) -> pd.DataFrame:
    """Replace EfficientNet-B0 statement embeddings and rebuild aligned features."""
    cfg = load_config(); names = list(cfg.get("efficientnet_features", [])); expected = KEYS + names
    missing = [c for c in expected if c not in new_features.columns]
    if missing: raise ProjectWorkflowError(f"EfficientNet feature data is missing columns: {missing[:10]}")
    source = PROCESSED / "efficientnet_features.csv"
    existing = _read_feature_source(source, names, "EfficientNet-B0")
    incoming = new_features[expected].copy()
    if incoming[KEYS].isna().any().any() or incoming[KEYS].duplicated().any(): raise ProjectWorkflowError("EfficientNet features contain blank or duplicate keys.")
    if not existing.empty and not incoming.empty:
        overlap = existing[KEYS].merge(incoming[KEYS], on="statement_id", suffixes=("_old", "_new"))
        if (overlap.speaker_id_old != overlap.speaker_id_new).any(): raise ProjectWorkflowError("EfficientNet speaker IDs conflict with stored rows.")
    existing = existing.loc[~existing.statement_id.astype(str).isin(incoming.statement_id.astype(str))]
    _write_csv_atomic(_concat_nonempty(existing, incoming), source)
    merged = merge_feature_sources(); invalidate_trained_models("EfficientNet-B0 visual features were extracted or revised; retrain models.")
    return merged
