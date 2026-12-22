"""Study-specific schema and import helpers for the original M2RF cohort.

The 3,720 frame observations and 89 participants are target/reported cohort
sizes. Templates contain blank research fields; no participant or observation
measurements are fabricated. Frame observations are aggregated to the
statement-level modelling unit to avoid treating repeated frames from one
speaker as independent test samples.
"""
from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from .schema import ROOT, load_config

STUDY_TARGETS = {
    "study_name": "Motive-Driven Multiclass Random Forest (M2RF)",
    "participant_target": 89,
    "frame_observation_target": 3720,
    "legacy_reported_class_distribution": {
        "truth": 1500,
        "lie": 1440,
        "uncertain": 780,
    },
    "frame_observation_unit": "sampled video-frame observation",
    "primary_modelling_unit": "timestamped factual statement aggregated from linked frame observations",
    "warning": (
        "The target counts are taken from the supplied thesis description. Empty template rows are placeholders, "
        "not actual participants, observations, labels or feature values. The historic Truth/Lie/Uncertain counts are "
        "source-reported legacy labels and must be re-adjudicated under the motive-aware definitions; confirm "
        "the original LIWC codebook/export before reporting feature reproduction."
    ),
}


def frame_observation_columns() -> list[str]:
    cfg = load_config()
    return [
        "observation_id", "participant_id", "speaker_id", "interview_id", "video_id",
        "statement_id", "frame_index", "timestamp_seconds", *cfg["au_features"], "AU45_coding_source",
    ]


def create_study_templates(root: Path = ROOT) -> dict[str, Path]:
    """Create profile, 89-slot participant register and 3,720-row blank frame template."""
    root = Path(root)
    data = root / "data"
    metadata = data / "metadata"
    templates = data / "templates"
    metadata.mkdir(parents=True, exist_ok=True)
    templates.mkdir(parents=True, exist_ok=True)

    profile_path = root / "config" / "study_profile.json"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    if not profile_path.exists():
        profile_path.write_text(json.dumps(STUDY_TARGETS, indent=2), encoding="utf-8")

    participant_template = templates / "participants_89_template.csv"
    if not participant_template.exists():
        participant_rows = pd.DataFrame({
            "participant_id": [f"P{i:03d}" for i in range(1, STUDY_TARGETS["participant_target"] + 1)],
            "speaker_id": [""] * STUDY_TARGETS["participant_target"],
            "interview_id": [""] * STUDY_TARGETS["participant_target"],
            "cohort": [""] * STUDY_TARGETS["participant_target"],
            "registration_status": ["unassigned_slot"] * STUDY_TARGETS["participant_target"],
            "source_reference": [""] * STUDY_TARGETS["participant_target"],
        })
        participant_rows.to_csv(participant_template, index=False)

    participants_path = metadata / "participants.csv"
    if not participants_path.exists():
        pd.read_csv(participant_template, dtype=str, keep_default_na=False).to_csv(participants_path, index=False)

    frame_template = templates / "frame_observations_3720_template.csv"
    if not frame_template.exists():
        cfg = load_config()
        columns = frame_observation_columns()
        frame_rows = pd.DataFrame({column: [""] * STUDY_TARGETS["frame_observation_target"] for column in columns})
        frame_rows["observation_id"] = [f"OBS{i:04d}" for i in range(1, STUDY_TARGETS["frame_observation_target"] + 1)]
        frame_rows.to_csv(frame_template, index=False)

    return {
        "profile": profile_path,
        "participants": participants_path,
        "participants_template": participant_template,
        "frame_template": frame_template,
    }


def validate_frame_observations(frame: pd.DataFrame, *, require_target_counts: bool = True) -> dict:
    cfg = load_config()
    required = frame_observation_columns()
    missing = [c for c in required if c not in frame.columns]
    issues: list[str] = []
    warnings: list[str] = []
    if missing:
        return {"valid": False, "issues": [f"Missing required columns: {missing}"], "warnings": [],
                "observation_count": len(frame), "participant_count": 0, "statement_count": 0}

    data = frame.copy()
    for col in ["observation_id", "participant_id", "speaker_id", "interview_id", "video_id", "statement_id"]:
        data[col] = data[col].astype(str).str.strip()
    if data.observation_id.eq("").any() or data.observation_id.duplicated().any():
        issues.append("observation_id values must be populated and unique.")
    for col in ["participant_id", "speaker_id", "interview_id", "video_id", "statement_id"]:
        if data[col].eq("").any():
            issues.append(f"Every frame observation requires {col}.")
    frame_index = pd.to_numeric(data.frame_index, errors="coerce")
    timestamps = pd.to_numeric(data.timestamp_seconds, errors="coerce")
    if frame_index.isna().any() or (frame_index < 0).any():
        issues.append("frame_index must contain non-negative numeric frame indices.")
    if timestamps.isna().any() or (timestamps < 0).any():
        issues.append("timestamp_seconds must contain non-negative numeric timestamps.")
    numeric_aus = data[cfg["au_features"]].apply(pd.to_numeric, errors="coerce")
    if numeric_aus.isna().all(axis=1).any():
        warnings.append(f"{int(numeric_aus.isna().all(axis=1).sum())} observations have no usable AU measurements.")
    out_of_range = ((numeric_aus < 0) | (numeric_aus > 1)).any(axis=1) & numeric_aus.notna().any(axis=1)
    if out_of_range.any():
        warnings.append(f"{int(out_of_range.sum())} observations contain AU values outside 0–1; verify the extraction scale before importing.")
    if "AU45" in numeric_aus.columns:
        au45_populated = numeric_aus["AU45"].notna()
        source_text = data["AU45_coding_source"].astype(str).str.strip()
        no_source = au45_populated & source_text.eq("")
        if no_source.any():
            issues.append("AU45 values require AU45_coding_source provenance (e.g. human FACS coder ID or validated external detector).")
        if numeric_aus["AU45"].isna().all():
            warnings.append("AU45 is missing for all frame observations. The original 17-AU M2RF feature matrix cannot be trained until AU45 is supplied through human FACS coding or a validated external detector.")

    participant_count = int(data.loc[data.participant_id.ne(""), "participant_id"].nunique())
    statement_count = int(data.loc[data.statement_id.ne(""), "statement_id"].nunique())
    mapping_check = data.groupby("statement_id").agg(
        participant_n=("participant_id", "nunique"), speaker_n=("speaker_id", "nunique")
    )
    invalid_mapping = mapping_check.loc[(mapping_check.participant_n != 1) | (mapping_check.speaker_n != 1)]
    if not invalid_mapping.empty:
        issues.append("Each statement_id must map to exactly one participant_id and one speaker_id. Invalid statement IDs: " + ", ".join(invalid_mapping.index.astype(str).tolist()[:10]))
    if require_target_counts:
        if len(data) != STUDY_TARGETS["frame_observation_target"]:
            issues.append(f"Expected exactly {STUDY_TARGETS['frame_observation_target']} frame observations for the original cohort profile; found {len(data)}.")
        if participant_count != STUDY_TARGETS["participant_target"]:
            issues.append(f"Expected exactly {STUDY_TARGETS['participant_target']} distinct pseudonymous participants; found {participant_count}.")
    else:
        if len(data) != STUDY_TARGETS["frame_observation_target"]:
            warnings.append(f"Current frame-observation count is {len(data)}; original cohort target is {STUDY_TARGETS['frame_observation_target']}.")
        if participant_count != STUDY_TARGETS["participant_target"]:
            warnings.append(f"Current participant count is {participant_count}; original cohort target is {STUDY_TARGETS['participant_target']}.")

    dup_keys = data.duplicated(["video_id", "frame_index"], keep=False)
    if dup_keys.any():
        warnings.append(f"{int(dup_keys.sum())} repeated video_id/frame_index combinations found; verify whether multiple rows refer to the same image frame.")
    return {
        "valid": not issues,
        "issues": issues,
        "warnings": warnings,
        "observation_count": int(len(data)),
        "participant_count": participant_count,
        "statement_count": statement_count,
        "au_feature_count": len(cfg["au_features"]),
        "expected_au_features": cfg["au_features"],
        "target_observations": STUDY_TARGETS["frame_observation_target"],
        "target_participants": STUDY_TARGETS["participant_target"],
    }


def aggregate_frame_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse frame-level AU samples to one median AU vector per statement/speaker."""
    cfg = load_config()
    report = validate_frame_observations(frame, require_target_counts=False)
    if report["issues"]:
        raise ValueError("Frame-observation validation failed: " + " | ".join(report["issues"]))
    data = frame.copy()
    for col in cfg["au_features"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    grouped = data.groupby(["statement_id", "speaker_id"], dropna=False)
    aggregated = grouped[cfg["au_features"]].median().reset_index()
    counts = grouped.size().rename("source_frame_observation_count").reset_index()
    aggregated = aggregated.merge(counts, on=["statement_id", "speaker_id"], validate="one_to_one")
    return aggregated


def save_participant_register(frame: pd.DataFrame, root: Path = ROOT) -> dict:
    """Validate and persist a pseudonymous 89-participant register."""
    required = ["participant_id", "speaker_id", "interview_id", "cohort", "registration_status", "source_reference"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Participant register is missing columns: {missing}")
    data = frame[required].copy().fillna("")
    for col in required:
        data[col] = data[col].astype(str).str.strip()
    active = data.loc[data.registration_status.str.lower().isin(["registered", "active", "enrolled"])].copy()
    if active.participant_id.eq("").any() or active.participant_id.duplicated().any():
        raise ValueError("Registered participant IDs must be populated and unique.")
    for col in ["speaker_id", "interview_id", "cohort"]:
        if active[col].eq("").any():
            raise ValueError(f"Every registered participant requires a populated {col} mapping.")
    if len(active) != STUDY_TARGETS["participant_target"]:
        raise ValueError(f"The original cohort profile expects 89 registered participants; found {len(active)} active participant rows.")
    target = Path(root) / "data" / "metadata" / "participants.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(target, index=False)
    return {"registered_participants": int(len(active)), "participant_target": STUDY_TARGETS["participant_target"], "path": str(target)}


def save_frame_observations(frame: pd.DataFrame, root: Path = ROOT, *, require_target_counts: bool = True) -> dict:
    """Validate and persist frame-level AU observations without inventing data.

    All statement-to-participant mappings are checked before either the frame
    file or statement manifest is changed, avoiding partial writes on failure.
    """
    report = validate_frame_observations(frame, require_target_counts=require_target_counts)
    if report["issues"]:
        raise ValueError("Frame-observation validation failed: " + " | ".join(report["issues"]))
    columns = frame_observation_columns()
    data = frame[columns].copy()
    root = Path(root)
    manifest_path = root / "data" / "metadata" / "statements.csv"
    statements = None
    participant_path = root / "data" / "metadata" / "participants.csv"
    if require_target_counts:
        if not participant_path.exists():
            raise ValueError("Complete and save the 89-participant pseudonymous register before importing the original 3,720 frame observations.")
        participant_register = pd.read_csv(participant_path, dtype=str, keep_default_na=False)
        active = participant_register.loc[
            participant_register.registration_status.astype(str).str.lower().isin(["registered", "active", "enrolled"])
        ]
        if active.participant_id.astype(str).str.strip().nunique() != STUDY_TARGETS["participant_target"]:
            raise ValueError("The participant register must contain 89 distinct registered participant IDs before the strict 3,720-observation import.")
        unknown_participants = sorted(set(data.participant_id.astype(str)) - set(active.participant_id.astype(str)))
        if unknown_participants:
            raise ValueError(f"Frame observations contain participant IDs not in the active 89-person register: {unknown_participants[:10]}")
    if manifest_path.exists():
        statements = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        mapping_counts = data.groupby("statement_id").agg(
            participant_count=("participant_id", "nunique"), speaker_count=("speaker_id", "nunique"),
            interview_count=("interview_id", "nunique"),
            participant_id=("participant_id", "first"), speaker_id=("speaker_id", "first"),
            interview_id=("interview_id", "first"),
        ).reset_index()
        invalid = mapping_counts.loc[(mapping_counts.participant_count != 1) | (mapping_counts.speaker_count != 1) | (mapping_counts.interview_count != 1)]
        if not invalid.empty:
            raise ValueError(f"Some statement IDs map to more than one participant or speaker: {invalid.statement_id.astype(str).tolist()[:10]}")
        if "participant_id" not in statements.columns:
            statements["participant_id"] = ""
        manifest_lookup = statements.set_index(statements.statement_id.astype(str), drop=False)
        linked_ids = set(mapping_counts.statement_id.astype(str))
        unknown_ids = sorted(linked_ids - set(manifest_lookup.index.astype(str)))
        if unknown_ids:
            raise ValueError(f"Frame observations reference statement IDs absent from the statement manifest: {unknown_ids[:10]}")
        mapping = mapping_counts.set_index("statement_id")
        for sid, info in mapping.iterrows():
            current = manifest_lookup.loc[str(sid)]
            if isinstance(current, pd.DataFrame):
                raise ValueError(f"Statement ID {sid} is not unique in the statement manifest.")
            if str(current.get("speaker_id", "")) != str(info.speaker_id):
                raise ValueError(f"Participant/speaker mapping mismatch for statement {sid}.")
            if str(current.get("interview_id", "")) != str(info.interview_id):
                raise ValueError(f"Interview mapping mismatch for statement {sid}.")
            if str(current.get("participant_id", "")).strip() not in {"", str(info.participant_id)}:
                raise ValueError(f"Existing participant mapping conflicts with frame observations for statement {sid}.")
            statements.loc[statements.statement_id.astype(str) == str(sid), "participant_id"] = str(info.participant_id)

    target = root / "data" / "processed" / "frame_observations.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(target, index=False)
    if statements is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        statements.to_csv(manifest_path, index=False)
    return {**report, "saved_path": str(target)}
