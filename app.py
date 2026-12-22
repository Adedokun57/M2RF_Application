"""Local end-to-end Streamlit interface for the statement research workflow."""
from __future__ import annotations

from pathlib import Path
import io
import json
import zipfile
import os
import subprocess
import sys
import hashlib
import shutil

import joblib
import pandas as pd
import streamlit as st

from src.schema import ROOT, load_config
from src.validation import validate_project
from src.modeling import train_all, train_three_class_random_forest, train_m2rf_motive_benchmark, predict, ResearchDataError
from src.reliability import calculate_reliability, latest_ratings
from src.liwc_integration import (
    export_statement_texts,
    prepare_liwc_export,
    LIWCImportError,
    merge_liwc_provenance_keys,
)
from src.liwc_cli import (
    prepare_liwc22_batch, run_liwc22_cli, find_liwc_cli, LIWCCLIError,
)
from src.project import (
    DATA, METADATA, PROCESSED, VIDEO_COLUMNS, STATEMENT_COLUMNS,
    ensure_project_structure, load_videos, load_statements,
    register_interview_video, statements_for_interview,
    save_interview_statements, save_evidence_adjudication, save_model_prediction, resolve_video_path,
    save_reviewer_annotation, load_reviewer_annotations, load_adjudication_resolutions,
    resolve_statement_adjudication,
    extract_interview_aus, upsert_au_features, upsert_liwc_features,
    merge_feature_sources, upsert_efficientnet_features, update_video_processing_status,
    update_video_audio_visual_authorization, save_face_speaker_review,
    aggregate_interview_aus_from_confirmed_face_tracks,
    ProjectWorkflowError,
)
from src.audio_pipeline import (
    AudioWorkflowError, require_audio_visual_clearance,
    import_speech_turns_as_draft_statements,
)
from src.av_speaker_matching import extract_face_tracks, estimate_face_speaker_candidates, AVMatchingError
from src.efficientnet_features import extract_statement_embedding
from src.pilot_validation import (
    build_pilot_alignment_report, load_pilot_review, save_pilot_review,
    word_error_rate, approximate_diarization_error_rate,
    evaluate_face_speaker_reference, compare_au_reference,
)
from src.study_profile import (
    STUDY_TARGETS, create_study_templates, validate_frame_observations,
    save_participant_register, save_frame_observations, aggregate_frame_observations,
)
from src.model_registry import split_model_paths, is_primary_m2rf_bundle, validate_primary_m2rf_prediction

st.set_page_config(page_title="M2RF Research Application", page_icon="🔬", layout="wide")
ensure_project_structure()
CONFIG = load_config()

# ---------------------------------------------------------------------------
# Institutional visual system. This layer changes presentation only; research
# workflows, model inputs/outputs, adjudication and persistence remain untouched.
# ---------------------------------------------------------------------------
if "m2rf_appearance" not in st.session_state:
    st.session_state["m2rf_appearance"] = "Light"

with st.sidebar:
    st.markdown("<div class='m2rf-side-kicker'>DISPLAY PREFERENCES</div>", unsafe_allow_html=True)
    st.radio("Appearance", ["Light", "Dark"], horizontal=True, key="m2rf_appearance", label_visibility="collapsed")

_dark = st.session_state["m2rf_appearance"] == "Dark"
_palette = {
    "bg": "#101923" if _dark else "#F4F6F9",
    "surface": "#172431" if _dark else "#FFFFFF",
    "surface2": "#1D2D3B" if _dark else "#EAF0F5",
    "text": "#E8EEF4" if _dark else "#1D2B3A",
    "muted": "#A8B6C4" if _dark else "#5C6B7A",
    "border": "#334657" if _dark else "#D8E0E8",
    "navy": "#8FB7E5" if _dark else "#17365D",
    "blue": "#6FA8DC" if _dark else "#2878A8",
    "green": "#77C69A" if _dark else "#205B3B",
    "red": "#F08A8F" if _dark else "#A52A32",
    "amber": "#E7BD68" if _dark else "#865D12",
}
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {{ --m2-bg:{_palette['bg']}; --m2-surface:{_palette['surface']}; --m2-surface2:{_palette['surface2']}; --m2-text:{_palette['text']}; --m2-muted:{_palette['muted']}; --m2-border:{_palette['border']}; --m2-navy:{_palette['navy']}; --m2-blue:{_palette['blue']}; --m2-green:{_palette['green']}; --m2-red:{_palette['red']}; --m2-amber:{_palette['amber']}; }}
html, body, [class*="st-"], [data-testid="stAppViewContainer"] {{ font-family:'Inter', 'Aptos', Arial, sans-serif !important; }}
.stApp, [data-testid="stAppViewContainer"] {{ background:var(--m2-bg); color:var(--m2-text); }}
[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ max-width:1500px; padding-top:1.7rem; padding-bottom:3rem; }}
[data-testid="stSidebar"] {{ background:var(--m2-surface); border-right:1px solid var(--m2-border); }}
[data-testid="stSidebar"] > div:first-child {{ padding-top:1.2rem; }}
.m2rf-side-kicker {{ color:var(--m2-muted); font-size:.68rem; font-weight:800; letter-spacing:.13em; margin:0 0 .35rem .1rem; }}
.m2rf-masthead {{ display:flex; align-items:center; gap:15px; padding:19px 22px; margin:0 0 18px 0; border:1px solid var(--m2-border); border-left:5px solid var(--m2-blue); border-radius:12px; background:var(--m2-surface); box-shadow:0 3px 14px rgba(20,40,60,.05); }}
.m2rf-mark {{ width:46px; height:46px; border-radius:10px; display:flex; align-items:center; justify-content:center; background:var(--m2-navy); color:white; font-weight:800; font-size:1.05rem; letter-spacing:-.04em; }}
.m2rf-overline {{ color:var(--m2-blue); font-size:.68rem; font-weight:800; letter-spacing:.15em; text-transform:uppercase; margin-bottom:3px; }}
.m2rf-heading {{ color:var(--m2-text); font-size:1.28rem; font-weight:800; letter-spacing:-.035em; line-height:1.25; }}
.m2rf-subheading {{ color:var(--m2-muted); font-size:.82rem; margin-top:4px; }}
h1,h2,h3 {{ color:var(--m2-text) !important; letter-spacing:-.025em; }}
h1 {{ font-weight:800 !important; }} h2 {{ font-weight:750 !important; }} h3 {{ font-weight:700 !important; }}
p, label, .stMarkdown {{ color:var(--m2-text); }}
[data-testid="stCaptionContainer"] {{ color:var(--m2-muted); }}
[data-testid="stTabs"] [role="tablist"] {{ gap:5px; border-bottom:1px solid var(--m2-border); padding-bottom:4px; }}
[data-testid="stTabs"] button[role="tab"] {{ border:1px solid transparent; border-radius:8px 8px 0 0; padding:10px 13px; color:var(--m2-muted); font-weight:650; }}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{ color:var(--m2-blue); background:var(--m2-surface); border-color:var(--m2-border); border-bottom:2px solid var(--m2-blue); }}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] {{ background:var(--m2-surface); border:1px solid var(--m2-border); border-radius:10px; }}
[data-testid="stMetric"] {{ background:var(--m2-surface); border:1px solid var(--m2-border); padding:13px 15px; border-radius:10px; }}
[data-testid="stMetricLabel"] {{ color:var(--m2-muted) !important; font-weight:600; }}
[data-testid="stMetricValue"] {{ color:var(--m2-text) !important; font-weight:750; }}
.stButton > button, [data-testid="stDownloadButton"] button {{ border-radius:8px; border:1px solid var(--m2-border); font-weight:650; min-height:2.55rem; }}
.stButton > button[kind="primary"] {{ background:var(--m2-navy); border-color:var(--m2-navy); color:white; }}
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div, [data-testid="stNumberInput"] input {{ background:var(--m2-surface) !important; color:var(--m2-text) !important; border-color:var(--m2-border) !important; border-radius:7px !important; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border:1px solid var(--m2-border); border-radius:8px; overflow:hidden; }}
[data-testid="stAlert"] {{ border-radius:9px; }}
hr {{ border-color:var(--m2-border) !important; }}
[data-testid="stSidebar"] .stRadio label {{ font-weight:600; }}
@media (max-width: 760px) {{ .block-container {{ padding-left:1rem; padding-right:1rem; }} .m2rf-heading {{ font-size:1.05rem; }} .m2rf-masthead {{ padding:14px; }} }}
</style>
<div class='m2rf-masthead'><div class='m2rf-mark'>M2</div><div><div class='m2rf-overline'>Research &amp; Analytics Workspace</div><div class='m2rf-heading'>Motive-Driven Multiclass Random Forest</div><div class='m2rf-subheading'>Multimodal statement research · Linguistic and facial feature analysis</div></div></div>""", unsafe_allow_html=True)

st.title("M2RF: Truth, Lie and Uncertain Classification")
st.caption("Primary research purpose: classify adjudicated statements into exactly three motive-aware classes — Truth, Intentional Lie, and Uncertain/non-deliberate falsehood.")
st.warning(
    "This application is not a lie detector. Automated facial and linguistic patterns cannot establish truth, "
    "intent, credibility, guilt or deception. Outputs must not be used for policing, employment, immigration, "
    "disciplinary, judicial, security or other consequential decisions."
)
primary_class_cols = st.columns(3)
primary_class_cols[0].success("**TRUTH**\n\nPredicted Truth")
primary_class_cols[1].error("**LIE / FALSEHOOD**\n\nPredicted Lie")
primary_class_cols[2].warning("**UNCERTAIN**\n\nPredicted Uncertain")

with st.sidebar:
    st.header("Local research project")
    st.success("Local-only mode · Files are stored in this project folder")
    st.code("data/metadata/videos.csv\ndata/metadata/statements.csv\ndata/raw_videos/\ndata/processed/", language="text")
    st.caption("Keep direct identifiers, consent forms and participant linkage keys outside the analysis workspace.")
    st.caption("Back up the project folder securely. The application does not provide encrypted database storage or role-based accounts.")


def _video_records() -> pd.DataFrame:
    return load_videos()


def _interview_options() -> list[str]:
    frame = _video_records()
    return frame.interview_id.astype(str).tolist() if not frame.empty else []


def _get_video(interview_id: str) -> dict:
    frame = _video_records()
    found = frame.loc[frame.interview_id.astype(str) == str(interview_id)]
    if len(found) != 1:
        raise ProjectWorkflowError(f"Expected one registered video for interview {interview_id}; found {len(found)}.")
    return found.iloc[0].to_dict()


def _safe_float(value):
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def _save_liwc_import_for_interview(
    liwc_export: pd.DataFrame,
    key_map: pd.DataFrame | None,
    record_column: str | None,
    mapping: dict,
    provenance: dict,
    interview_id: str,
) -> tuple[pd.DataFrame, dict]:
    features, metadata = prepare_liwc_export(liwc_export, key_map, record_column, mapping, provenance)
    manifest = statements_for_interview(interview_id)
    if key_map is not None and "transcript_sha256" in key_map.columns:
        current_hashes = {
            str(row.statement_id): hashlib.sha256(str(row.transcript).encode("utf-8")).hexdigest()
            for row in manifest.itertuples(index=False)
        }
        for statement_id, group in key_map.groupby(key_map.statement_id.astype(str)):
            saved_hashes = set(group.transcript_sha256.astype(str)) - {"", "nan", "None"}
            if saved_hashes and (len(saved_hashes) != 1 or current_hashes.get(str(statement_id)) not in saved_hashes):
                raise LIWCImportError(
                    f"Transcript text for statement {statement_id} changed after LIWC files were exported. "
                    "Re-export the current transcript and run LIWC again before importing results."
                )
    allowed = set(manifest.statement_id.astype(str))
    imported = set(features.statement_id.astype(str))
    unexpected = sorted(imported - allowed)
    if unexpected:
        raise LIWCImportError(
            "The LIWC export contains statement IDs that do not belong to the selected interview: "
            + ", ".join(unexpected[:10])
        )
    if features.empty:
        raise LIWCImportError("The LIWC export did not produce any statement rows for this interview.")
    speaker_map = dict(zip(manifest.statement_id.astype(str), manifest.speaker_id.astype(str)))
    mismatch = features.loc[
        features.apply(lambda row: speaker_map.get(str(row.statement_id)) != str(row.speaker_id), axis=1),
        "statement_id",
    ].astype(str).tolist()
    if mismatch:
        raise LIWCImportError(f"Speaker IDs in the LIWC export do not match the selected interview for: {mismatch[:10]}")
    combined = upsert_liwc_features(features)
    metadata["interview_id"] = interview_id
    metadata["imported_statement_ids"] = features.statement_id.astype(str).tolist()
    (PROCESSED / f"liwc_import_{interview_id}.metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    provenance_dir = PROCESSED / "liwc_provenance"
    provenance_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = provenance_dir / f"{interview_id}.csv"
    existing_provenance = pd.read_csv(provenance_path, dtype=str).fillna("") if provenance_path.exists() else pd.DataFrame()
    imported_ids = set(features.statement_id.astype(str))
    if key_map is not None and {"statement_id", "speaker_id", "transcript_sha256"}.issubset(key_map.columns):
        incoming_key = key_map.loc[
            key_map.statement_id.astype(str).isin(imported_ids),
            ["statement_id", "speaker_id", "transcript_sha256"],
        ].copy()
        merged_provenance = merge_liwc_provenance_keys(
            existing_provenance, incoming_key, imported_ids, interview_id
        )
        merged_provenance.to_csv(provenance_path, index=False)
    else:
        # Remove old hashes for newly imported rows. Retaining them would falsely
        # imply that an unkeyed replacement export was generated from the same text.
        merged_provenance = merge_liwc_provenance_keys(
            existing_provenance, None, imported_ids, interview_id
        )
        if merged_provenance.empty:
            provenance_path.unlink(missing_ok=True)
        else:
            merged_provenance.to_csv(provenance_path, index=False)
        st.warning("LIWC results were imported without a statement-level transcript hash key. Transcript provenance for these imported statements is now marked unverified. Re-run using the prepared key map for pilot validation.")
    return combined, metadata


def _liwc_mapping_interface(export_df: pd.DataFrame, prefix: str) -> dict:
    normalized = lambda value: "".join(ch for ch in str(value).strip().lower().lstrip("%") if ch.isalnum())
    source_columns = list(export_df.columns)
    mapping = {}
    columns = st.columns(2)
    for index, category in enumerate(CONFIG["liwc_features"]):
        matches = [col for col in source_columns if normalized(col) == normalized(category)]
        options = ["-- Select source column --"] + source_columns
        default = options.index(matches[0]) if matches else 0
        with columns[index % 2]:
            selected = st.selectbox(category, options, index=default, key=f"{prefix}_{category}")
        mapping[category] = None if selected == options[0] else selected
    return mapping


def _zip_liwc_inputs(folder: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(folder.glob("*")):
            if file.is_file():
                archive.write(file, arcname=file.name)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Interview workspace: register interview, review segments, process modalities
# ---------------------------------------------------------------------------
tabs = st.tabs([
    "Interview workspace",
    "Audio & speaker analysis",
    "Pilot validation",
    "Dataset validation",
    "Model training & evaluation",
    "Primary M2RF prediction",
    "Method & safeguards",
    "Factual evidence audit",
    "Independent review & reliability",
    "Original M2RF study profile",
])

with tabs[0]:
    st.header("Interview workspace")
    st.write(
        "Register a locally held interview, create or review timestamped statement segments, "
        "extract facial features, prepare transcripts for licensed LIWC analysis, import LIWC output, "
        "and inspect the aligned statement-level feature records."
    )

    with st.expander("A. Register a new interview and video", expanded=not bool(_interview_options())):
        st.info(
            "The uploaded video is copied into this local project folder. Only register a file after "
            "the relevant institutional ethics and source-rights checks have been completed. Public availability "
            "alone does not establish permission to download or reuse a video."
        )
        with st.form("register_interview_form", clear_on_submit=True):
            reg_cols = st.columns(2)
            with reg_cols[0]:
                interview_id = st.text_input("Interview ID", placeholder="INT001")
                video_id = st.text_input("Video ID", placeholder="VID001")
                cohort = st.selectbox("Research cohort", ["consented", "archival", "pilot", "other"])
                source_type = st.selectbox("Source type", ["consented_interview", "archival_public_interview", "other"])
            with reg_cols[1]:
                source_url = st.text_input("Original source URL (optional)")
                retrieval_date = st.text_input("Retrieval / collection date (YYYY-MM-DD)")
                rights_status = st.selectbox("Source-rights status", ["pending", "approved", "permitted", "licensed", "public_domain"])
                ethics_status = st.selectbox("Ethics status", ["pending", "approved", "waived"])
                audio_visual_processing_authorized = st.checkbox(
                    "Approved consent/ethics scope explicitly covers voice processing, transcription, diarisation and audiovisual face/speaker analysis",
                    value=False,
                )
                audio_visual_authorization_reference = st.text_input("Consent/ethics approval reference (do not enter participant names)")
            uploaded_video = st.file_uploader(
                "Interview video file (upload, or use the local-path field below)",
                type=["mp4", "mov", "avi", "mkv", "m4v", "webm"], key="new_interview_video"
            )
            local_video_path = st.text_input(
                "Alternatively, enter an existing video path on this computer",
                placeholder=r"C:\Research\Videos\interview01.mp4",
            )
            submitted = st.form_submit_button("Register interview locally", type="primary")
        if submitted:
            try:
                if uploaded_video is None and not local_video_path.strip():
                    raise ProjectWorkflowError("Choose a video file or enter its local file path.")
                record = register_interview_video(
                    interview_id=interview_id,
                    video_id=video_id,
                    cohort=cohort,
                    source_type=source_type,
                    source_url=source_url,
                    rights_status=rights_status,
                    ethics_status=ethics_status,
                    retrieval_date=retrieval_date,
                    original_filename=uploaded_video.name if uploaded_video is not None else Path(local_video_path).name,
                    content=uploaded_video.getvalue() if uploaded_video is not None else None,
                    source_file_path=local_video_path.strip() if uploaded_video is None else None,
                    audio_visual_processing_authorized=audio_visual_processing_authorized,
                    audio_visual_authorization_reference=audio_visual_authorization_reference,
                )
                st.success(f"Registered interview {record['interview_id']} and stored its video locally.")
                st.caption(f"Local file: {record['local_video_path']}")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    videos = _video_records()
    if videos.empty:
        st.info("No interviews are registered yet. Use the registration panel above or initialise data/metadata/videos.csv with approved local video paths.")
    else:
        selected_interview = st.selectbox(
            "Select an interview",
            videos.interview_id.astype(str).tolist(),
            format_func=lambda value: f"{value} · {videos.loc[videos.interview_id.astype(str) == value, 'cohort'].iloc[0]} · {videos.loc[videos.interview_id.astype(str) == value, 'video_id'].iloc[0]}",
            key="workspace_interview",
        )
        video_record = _get_video(selected_interview)
        video_path = resolve_video_path(video_record["local_video_path"])
        status_cols = st.columns(4)
        status_cols[0].metric("Interview", selected_interview)
        status_cols[1].metric("Rights status", video_record.get("rights_status", "not recorded"))
        status_cols[2].metric("Ethics status", video_record.get("ethics_status", "not recorded"))
        status_cols[3].metric("Video file", "Found" if video_path.is_file() else "Missing")
        with st.expander("Review audio/visual processing authorisation", expanded=False):
            existing_authorised = str(video_record.get("audio_visual_processing_authorized", "")).lower() in {"true", "1", "yes", "approved"}
            with st.form(f"av_authorisation_{selected_interview}"):
                av_authorised = st.checkbox(
                    "The approved consent/ethics scope covers local voice processing, transcription, speaker diarisation and audiovisual face/speaker matching.",
                    value=existing_authorised,
                )
                av_reference = st.text_input(
                    "Approval/consent protocol reference (no direct identifiers)",
                    value=str(video_record.get("audio_visual_authorization_reference", "")),
                )
                save_av_authorisation = st.form_submit_button("Save audio/visual processing authorisation")
            if save_av_authorisation:
                try:
                    update_video_audio_visual_authorization(selected_interview, av_authorised, av_reference)
                    st.success("Audio/visual processing authorisation record updated. This is a researcher declaration, not independent verification.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if video_path.is_file():
            with st.expander("Open interview video", expanded=False):
                st.video(str(video_path))
                st.caption(f"Local source: {video_path}")
        else:
            st.error(f"The registered video path does not exist: {video_path}")

        st.divider()
        st.subheader("B. Create and review statement segments")
        st.write(
            "Add one row for each statement or atomic factual claim. Timestamps must refer to the registered video. "
            "Use pseudonymous speaker IDs. Evidence labels can remain pending while the statement is being prepared."
        )
        current = statements_for_interview(selected_interview)
        editor_columns = [
            "statement_id", "speaker_id", "participant_id", "statement_start_seconds", "statement_end_seconds",
            "transcript", "language", "label", "annotation_status", "evidence_id",
            "include_for_training", "face_speaker_reviewed", "face_speaker_review_notes",
        ]
        if current.empty:
            editor_input = pd.DataFrame([{column: "" for column in editor_columns}])
            editor_input["include_for_training"] = False
            editor_input["face_speaker_reviewed"] = False
            editor_input["label"] = "indeterminate"
            editor_input["annotation_status"] = "pending"
            editor_input["language"] = "English"
        else:
            editor_input = current.reindex(columns=editor_columns).copy()
            editor_input["include_for_training"] = editor_input["include_for_training"].astype(str).str.lower().isin(["true", "1", "yes"])
            editor_input["face_speaker_reviewed"] = editor_input["face_speaker_reviewed"].astype(str).str.lower().isin(["true", "1", "yes"])
        st.caption("For the original M2RF cohort workflow, assign each statement a stable pseudonymous participant_id (P001–P089). This is needed to group all statements from the same participant in train/test evaluation.")
        editor_input["statement_start_seconds"] = pd.to_numeric(editor_input["statement_start_seconds"], errors="coerce")
        editor_input["statement_end_seconds"] = pd.to_numeric(editor_input["statement_end_seconds"], errors="coerce")
        with st.form(f"statements_editor_{selected_interview}"):
            edited = st.data_editor(
                editor_input,
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key=f"statement_editor_{selected_interview}",
                column_config={
                    "statement_start_seconds": st.column_config.NumberColumn("Start (seconds)", min_value=0.0, step=0.1, format="%.2f"),
                    "statement_end_seconds": st.column_config.NumberColumn("End (seconds)", min_value=0.0, step=0.1, format="%.2f"),
                    "label": st.column_config.SelectboxColumn("Evidence label", options=["verified_truth", "verified_falsehood", "indeterminate"]),
                    "annotation_status": st.column_config.SelectboxColumn("Annotation status", options=["pending", "annotated", "adjudicated"]),
                    "include_for_training": st.column_config.CheckboxColumn("Include in training"),
                    "face_speaker_reviewed": st.column_config.CheckboxColumn("Face/speaker manually reviewed"),
                    "transcript": st.column_config.TextColumn("Transcript", width="large"),
                },
            )
            save_segments = st.form_submit_button("Save statement segments", type="primary")
        if save_segments:
            try:
                saved = save_interview_statements(selected_interview, video_record, edited)
                st.success(f"Saved {len(saved)} statement segment(s) for {selected_interview}.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        current = statements_for_interview(selected_interview)
        if not current.empty:
            st.subheader("Evidence-status overview")
            adjudicated_mask = current.annotation_status.astype(str).str.lower().eq("adjudicated")
            adjudicated_current = current.loc[adjudicated_mask]
            status_counts = adjudicated_current.label.astype(str).value_counts()
            status_cols = st.columns(3)
            for col, label, title in zip(status_cols, ["verified_truth", "verified_falsehood", "indeterminate"], ["TRUTH", "FALSEHOOD", "INDETERMINATE"]):
                count = int(status_counts.get(label, 0))
                pct = count / max(len(adjudicated_current), 1) * 100
                col.metric(title, count, f"{pct:.1f}% of adjudicated")
            pending_count = int((~adjudicated_mask).sum())
            st.caption(f"Pending / under review: {pending_count}. Pending statements are not counted as Indeterminate until an evidence decision is formally adjudicated.")
            display = current[[c for c in ["statement_id", "speaker_id", "participant_id", "transcript", "label", "annotation_status"] if c in current.columns]].copy()
            display["Evidence status"] = display.label.map({"verified_truth": "TRUTH (T)", "verified_falsehood": "FALSEHOOD (F)", "indeterminate": "INDETERMINATE (I)"}).fillna("PENDING")
            display.loc[display.annotation_status.astype(str).str.lower().ne("adjudicated"), "Evidence status"] = "PENDING / UNDER REVIEW"
            reviewer_history = load_reviewer_annotations()
            if not reviewer_history.empty:
                latest_review = latest_ratings(reviewer_history)
                review_counts = latest_review.groupby("statement_id").reviewer_id.nunique().to_dict()
                display["Independent reviewers"] = display.statement_id.astype(str).map(review_counts).fillna(0).astype(int)
            else:
                display["Independent reviewers"] = 0
            if "final_adjudication_status" in current.columns:
                display["Final adjudication"] = current.final_adjudication_status.fillna("").replace({"": "not resolved"}).values
            st.dataframe(display.drop(columns=["label"]), use_container_width=True, hide_index=True)
            st.markdown("**Review a particular segment in the video**")
            segment_ids = current.statement_id.astype(str).tolist()
            review_sid = st.selectbox("Statement to review", segment_ids, key=f"review_statement_{selected_interview}")
            review_row = current.loc[current.statement_id.astype(str) == review_sid].iloc[0]
            review_start = float(review_row.statement_start_seconds)
            review_end = float(review_row.statement_end_seconds)
            st.caption(f"{review_sid} · {review_start:.2f}s to {review_end:.2f}s · Speaker {review_row.speaker_id}")
            if video_path.is_file():
                st.video(str(video_path), start_time=max(0, int(review_start)))
            st.warning(
                "The audiovisual analysis tab can propose anonymous face-track/speaker correspondences from mouth-activity timing. "
                "Inspect the candidate contact sheet and the video segment, then confirm or reject the pair manually. "
                "Do not confirm a match when the speaker is off-screen, multiple people are speaking, the camera cuts, "
                "or the correspondence is uncertain."
            )

        st.divider()
        st.subheader("C. Extract facial Action Unit features")
        if not current.empty:
            st.write(f"{len(current)} statement segment(s) are registered for this interview.")
            st.caption(
                f"CPU processing is used. Frames are sampled at a fixed interval; frames with zero or multiple "
                f"detected faces are not used. Minimum valid-frame fraction: {CONFIG.get('minimum_face_valid_fraction', 0.25):.0%}."
            )
            sample_interval = st.number_input("Frame sampling interval (seconds; 0.05 = 20 samples/second)", min_value=0.05, max_value=5.0, value=0.05, step=0.05)
            if st.button("Process this interview's facial features", type="primary", key=f"extract_au_{selected_interview}"):
                progress_bar = st.progress(0, text="Preparing video extraction...")
                status_text = st.empty()
                try:
                    def report_progress(done: int, total: int, sid: str):
                        progress_bar.progress(min(1.0, done / max(total, 1)), text=f"Processing {sid} ({done}/{total})")
                        status_text.write(f"Current statement: {sid}")
                    with st.spinner("Extracting statement-level facial features. The first run may download Py-Feat model weights."):
                        av_dir = PROCESSED / "audiovisual" / selected_interview
                        if (av_dir / "face_track_samples.csv").exists() and (av_dir / "face_speaker_review.csv").exists():
                            au_features, audit = aggregate_interview_aus_from_confirmed_face_tracks(selected_interview)
                        else:
                            au_features, audit = extract_interview_aus(
                                selected_interview, sample_interval=float(sample_interval), progress_callback=report_progress
                            )
                        merged_features = upsert_au_features(au_features)
                        audit_path = PROCESSED / "au_extraction_audit.csv"
                        old_audit = pd.read_csv(audit_path, dtype=str) if audit_path.exists() else pd.DataFrame()
                        if not old_audit.empty and "statement_id" in old_audit.columns:
                            old_audit = old_audit.loc[~old_audit.statement_id.astype(str).isin(audit.statement_id.astype(str))]
                        pd.concat([old_audit, audit], ignore_index=True).to_csv(audit_path, index=False)
                        complete = int(audit.au_extraction_status.isin(["complete", "partial_manual_au_required"]).sum())
                        partial_au45 = int(audit.au_extraction_status.eq("partial_manual_au_required").sum())
                        update_video_processing_status(selected_interview, f"AU extraction attempted; {complete}/{len(audit)} segments had usable detected AU frames; {partial_au45} require AU45 coding")
                    progress_bar.progress(1.0, text="Facial feature extraction complete")
                    st.success(f"Processed {len(au_features)} statement records; {complete} passed the configured quality check.")
                    st.dataframe(audit, use_container_width=True)
                    if complete < len(audit):
                        st.warning("Some statements have no usable AU feature row because manual face/speaker review is incomplete or too few valid frames were available. Review the audit and segment records; missing values were not replaced with zeros.")
                    if partial_au45:
                        st.warning(f"{partial_au45} statement(s) have automated values for the other supported thesis AUs, but AU45 (blink) is not exposed by the installed Py-Feat Detectorv2 output. Use the Study Profile tab to download frame observations, add AU45 coding from an independent human FACS coder or validated external detector, record AU45_coding_source, re-import, and re-aggregate before M2RF training.")
                    st.dataframe(merged_features.loc[merged_features.statement_id.astype(str).isin(current.statement_id.astype(str))], use_container_width=True)
                except Exception as exc:
                    st.error(f"Facial extraction failed: {exc}")

        st.divider()
        st.subheader("D. Extract optional EfficientNet-B0 visual embeddings")
        st.write("EfficientNet-B0 is an ImageNet-pretrained, frozen visual feature extractor. For each statement, the app samples a limited number of frames and stores the mean and standard deviation of the 1,280-dimensional frame embeddings (2,560 values per statement). These are exploratory visual representations, not facial Action Units, emotion labels, or deception scores.")
        st.warning("This first integration processes sampled video frames as visual crops/full frames; it does not perform face recognition or guarantee that the visible person is the statement speaker. Only run it on videos cleared for audiovisual research. Manually review face/speaker correspondence and interpret the features as video-level visual context unless a face crop is independently verified.")
        st.caption("CPU-first settings for a 16 GB computer: start with a short excerpt, 1 frame/second and no more than 24 frames per statement. The first run downloads pretrained weights and may take time.")
        eff_interval = st.number_input("EfficientNet frame interval (seconds)", min_value=0.25, max_value=5.0, value=1.0, step=0.25, key=f"eff_interval_{selected_interview}")
        if st.button("Extract EfficientNet-B0 embeddings for this interview", key=f"extract_eff_{selected_interview}", disabled=(current.empty or not video_path.is_file())):
            rows=[]; errors=[]; progress=st.progress(0.0, text="Loading EfficientNet-B0 on CPU...")
            try:
                for idx, row in enumerate(current.itertuples(index=False), start=1):
                    try:
                        embedding = extract_statement_embedding(video_path, float(row.statement_start_seconds), float(row.statement_end_seconds), sample_interval=float(eff_interval), max_frames=24)
                        rows.append({"statement_id": str(row.statement_id), "speaker_id": str(row.speaker_id), **embedding})
                    except Exception as exc:
                        errors.append(f"{row.statement_id}: {exc}")
                    progress.progress(idx / len(current), text=f"Processed {idx}/{len(current)} statements")
                if rows:
                    eff_frame = pd.DataFrame(rows)
                    eff_names = CONFIG.get("efficientnet_features", [])
                    for col in eff_names:
                        if col not in eff_frame: eff_frame[col] = float("nan")
                    merged_eff = upsert_efficientnet_features(eff_frame[["statement_id", "speaker_id"] + eff_names])
                    st.success(f"Saved EfficientNet-B0 embeddings for {len(rows)} statement(s). Combined feature table now has {len(merged_eff)} row(s).")
                    st.dataframe(eff_frame[["statement_id", "speaker_id", "effb0_frames_used", "effb0_status"]], use_container_width=True)
                if errors: st.warning("Some statements could not be processed: " + " | ".join(errors[:10]))
            except Exception as exc: st.error(f"EfficientNet-B0 extraction failed: {exc}")

        st.divider()
        st.subheader("E. Prepare transcripts for licensed LIWC processing")
        current = statements_for_interview(selected_interview)
        if current.empty:
            st.info("Save statement segments before preparing transcript files.")
        else:
            st.write("The application exports one unmodified UTF-8 text file per statement. Stop words are retained. LIWC itself runs separately under your valid licence.")
            if st.button("Prepare this interview's LIWC transcript files", key=f"prepare_liwc_{selected_interview}"):
                try:
                    liwc_folder = PROCESSED / "liwc_inputs" / selected_interview
                    manifest_path = PROCESSED / f"statements_for_liwc_{selected_interview}.csv"
                    current.to_csv(manifest_path, index=False)
                    key_path = export_statement_texts(manifest_path, liwc_folder)
                    st.success(f"Prepared {len(current)} transcript file(s).")
                    st.code(str(liwc_folder), language="text")
                    st.write("Key map:")
                    st.dataframe(pd.read_csv(key_path), use_container_width=True)
                    st.download_button(
                        "Download transcript files and key map (.zip)",
                        data=_zip_liwc_inputs(liwc_folder),
                        file_name=f"{selected_interview}_liwc_inputs.zip",
                        mime="application/zip",
                    )
                except Exception as exc:
                    st.error(f"Could not prepare LIWC inputs: {exc}")

        st.divider()
        st.subheader("E. Run LIWC-22 directly from this application (academic CLI licence only)")
        st.write(
            "If your institution provides an eligible LIWC-22 academic licence with the official command-line companion, "
            "the application can prepare a statement-ID CSV, invoke the vendor's LIWC-22 CLI, and retain the output for "
            "the normal validation and import step. The application does not contain LIWC code or dictionaries."
        )
        st.info(
            "Before running: install LIWC-22 with its academic CLI, open the LIWC-22 desktop application or the "
            "LIWC-22 licence-validation application, and confirm the licence is active. The vendor states that one of "
            "these applications must be running before the CLI is called."
        )
        cli_cols = st.columns([2, 1])
        with cli_cols[0]:
            liwc_cli_executable = st.text_input(
                "LIWC-22 CLI executable path (optional if on PATH)",
                value="", placeholder=r"C:\Program Files\LIWC-22\LIWC-22-cli.exe",
                key=f"liwc_cli_path_{selected_interview}",
            )
        with cli_cols[1]:
            liwc_cli_dictionary = st.text_input(
                "Dictionary argument (optional)", value="", placeholder="Use installed default",
                key=f"liwc_cli_dictionary_{selected_interview}",
            )
        liwc_service_ready = st.checkbox(
            "I have opened LIWC-22 or its licence-validation application and verified that my academic licence is active.",
            value=False, key=f"liwc_cli_service_{selected_interview}",
        )
        cli_dir = PROCESSED / "liwc_cli" / selected_interview
        cli_input_path = cli_dir / "liwc22_input.csv"
        cli_output_path = cli_dir / "liwc22_output.csv"
        if st.button(
            "Prepare transcripts and run LIWC-22 CLI",
            type="primary", key=f"run_liwc_cli_{selected_interview}",
            disabled=(current.empty or not liwc_service_ready),
        ):
            try:
                with st.spinner("Preparing statement-keyed input and running the licensed LIWC-22 CLI..."):
                    input_path, key_path = prepare_liwc22_batch(current, cli_dir)
                    result_path, cli_metadata = run_liwc22_cli(
                        input_path, cli_output_path,
                        executable=liwc_cli_executable or None,
                        dictionary=liwc_cli_dictionary or None,
                        timeout_seconds=1800,
                    )
                st.session_state[f"liwc_cli_output_{selected_interview}"] = str(result_path)
                st.success(f"LIWC-22 CLI completed. {cli_metadata['output_rows']} output row(s) were written.")
                st.json(cli_metadata)
                st.rerun()
            except LIWCCLIError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not run LIWC-22 CLI: {exc}")

        if cli_output_path.exists():
            try:
                st.markdown("**Latest LIWC-22 CLI output**")
                cli_result_df = pd.read_csv(cli_output_path, dtype=str)
                st.dataframe(cli_result_df.head(8), use_container_width=True)
                cli_key_path = cli_dir / "liwc_key_map.csv"
                cli_key_map = pd.read_csv(cli_key_path, dtype=str) if cli_key_path.exists() else None
                if cli_key_map is None:
                    st.error("LIWC-22 key map is missing. Re-run the LIWC-22 workflow to regenerate statement identifiers.")
                else:
                    preferred_cols = [c for c in cli_result_df.columns if "id" in c.lower() or "record" in c.lower() or "source" in c.lower() or "text" in c.lower()]
                    default_record_index = cli_result_df.columns.get_loc(preferred_cols[0]) if preferred_cols else 0
                    cli_record_column = st.selectbox(
                        "LIWC-22 output column containing the statement ID",
                        list(cli_result_df.columns), index=default_record_index,
                        key=f"liwc_cli_record_col_{selected_interview}",
                    )
                    st.markdown("**Map LIWC-22 columns to the pre-specified study variables**")
                    cli_mapping = _liwc_mapping_interface(cli_result_df, prefix=f"liwc_cli_map_{selected_interview}")
                    cli_provenance_cols = st.columns(3)
                    with cli_provenance_cols[0]:
                        cli_product_version = st.text_input("LIWC-22 product version", value="LIWC-22 (record exact installed version)", key=f"liwc_cli_version_{selected_interview}")
                    with cli_provenance_cols[1]:
                        cli_dict_version = st.text_input("Dictionary/language version", value=liwc_cli_dictionary or "LIWC-22 default dictionary (verify)", key=f"liwc_cli_dict_version_{selected_interview}")
                    with cli_provenance_cols[2]:
                        cli_analysis_settings = st.text_input("Analysis settings", value="CLI mode wc; one row per statement", key=f"liwc_cli_settings_{selected_interview}")
                    if st.button("Validate and import LIWC-22 CLI results", type="primary", key=f"import_liwc_cli_{selected_interview}"):
                        try:
                            cli_provenance = {
                                "product_version": cli_product_version.strip(),
                                "dictionary": cli_dict_version.strip(),
                                "analysis_settings": cli_analysis_settings.strip(),
                                "execution_method": "Official LIWC-22 academic CLI invoked by the research application",
                                "cli_metadata_file": str(cli_dir / "liwc22_cli_run_metadata.json"),
                            }
                            merged, metadata = _save_liwc_import_for_interview(
                                cli_result_df, cli_key_map, cli_record_column, cli_mapping,
                                cli_provenance, selected_interview,
                            )
                            st.success(f"Imported LIWC-22 measurements for {len(metadata['imported_statement_ids'])} statement(s).")
                            st.dataframe(merged.loc[merged.statement_id.astype(str).isin(current.statement_id.astype(str))], use_container_width=True)
                        except Exception as exc:
                            st.error(f"LIWC-22 output validation/import failed: {exc}")
            except Exception as exc:
                st.error(f"Could not read the saved LIWC-22 output: {exc}")

        st.divider()
        st.subheader("F. Import results from the LIWC desktop interface or another licensed export")
        st.write(
            "Use this fallback when you have LIWC desktop output that was produced manually, or when your LIWC product/licence "
            "does not include the academic CLI. Upload the genuine licensed CSV export; the application still does not calculate "
            "LIWC scores or supply a LIWC dictionary."
        )
        liwc_file = st.file_uploader("Licensed LIWC CSV export", type="csv", key=f"liwc_upload_{selected_interview}")
        if liwc_file is not None:
            try:
                liwc_df = pd.read_csv(liwc_file, dtype=str)
                st.write("Export preview", liwc_df.head(5))
                key_map_path = PROCESSED / "liwc_inputs" / selected_interview / "liwc_key_map.csv"
                key_map_df = pd.read_csv(key_map_path, dtype=str) if key_map_path.exists() else None
                record_column = None
                has_direct_ids = {"statement_id", "speaker_id"}.issubset(liwc_df.columns)
                if not has_direct_ids:
                    if key_map_df is None:
                        st.error("Prepare LIWC transcript files first or provide an export containing statement_id and speaker_id.")
                    else:
                        record_column = st.selectbox("LIWC export column containing the transcript filename/document ID", list(liwc_df.columns), key=f"liwc_record_col_{selected_interview}")
                st.markdown("**Map LIWC output columns to the configured study variables**")
                mapping = _liwc_mapping_interface(liwc_df, prefix=f"workspace_liwc_{selected_interview}")
                provenance_cols = st.columns(3)
                with provenance_cols[0]:
                    liwc_version = st.text_input("LIWC product/version", key=f"liwc_ver_{selected_interview}")
                with provenance_cols[1]:
                    liwc_dictionary = st.text_input("Dictionary/language version", key=f"liwc_dict_{selected_interview}")
                with provenance_cols[2]:
                    liwc_settings = st.text_input("Analysis settings", key=f"liwc_set_{selected_interview}")
                if st.button("Validate and import LIWC results", type="primary", key=f"do_liwc_import_{selected_interview}"):
                    try:
                        provenance = {
                            "product_version": liwc_version.strip() or "Not recorded",
                            "dictionary": liwc_dictionary.strip() or "Not recorded",
                            "analysis_settings": liwc_settings.strip() or "Not recorded",
                        }
                        merged, metadata = _save_liwc_import_for_interview(
                            liwc_df, key_map_df if not has_direct_ids else None,
                            record_column, mapping, provenance, selected_interview,
                        )
                        st.success(f"Imported LIWC features for {len(metadata['imported_statement_ids'])} statement(s).")
                        if "Not recorded" in provenance.values():
                            st.warning("One or more LIWC provenance fields are incomplete. Verify and record them before thesis analysis.")
                        st.dataframe(merged.loc[merged.statement_id.astype(str).isin(current.statement_id.astype(str))], use_container_width=True)
                    except Exception as exc:
                        st.error(f"LIWC import failed: {exc}")
            except Exception as exc:
                st.error(f"Could not read the LIWC export: {exc}")

        st.divider()
        st.subheader("G. Inspect the aligned statement-level features")
        feature_path = PROCESSED / "features.csv"
        if feature_path.exists() and not current.empty:
            all_features = pd.read_csv(feature_path, dtype={"statement_id": str, "speaker_id": str})
            interview_features = all_features.loc[all_features.statement_id.astype(str).isin(current.statement_id.astype(str))].copy()
            if not interview_features.empty:
                au_cols = CONFIG["au_features"]
                liwc_cols = CONFIG["liwc_features"]
                au_coverage = interview_features[au_cols].notna().mean(axis=1)
                liwc_coverage = interview_features[liwc_cols].notna().mean(axis=1)
                coverage = interview_features[["statement_id", "speaker_id"]].copy()
                coverage["AU feature coverage"] = au_coverage
                coverage["LIWC feature coverage"] = liwc_coverage
                coverage["Combined feature coverage"] = interview_features[au_cols + liwc_cols].notna().mean(axis=1)
                st.dataframe(coverage, use_container_width=True)
                inspect_id = st.selectbox("Statement feature record to inspect", interview_features.statement_id.astype(str).tolist(), key=f"inspect_feature_{selected_interview}")
                inspect_row = interview_features.loc[interview_features.statement_id.astype(str) == inspect_id].iloc[0]
                st.dataframe(inspect_row.rename("value").to_frame(), use_container_width=True)
                st.download_button(
                    "Download this interview's feature records",
                    interview_features.to_csv(index=False).encode("utf-8"),
                    file_name=f"{selected_interview}_statement_features.csv",
                    mime="text/csv",
                )
                audit_path = PROCESSED / "au_extraction_audit.csv"
                if audit_path.exists():
                    audit_df = pd.read_csv(audit_path, dtype=str)
                    interview_audit = audit_df.loc[audit_df.interview_id.astype(str) == str(selected_interview)]
                    if not interview_audit.empty:
                        st.caption("Facial extraction quality and manual-review audit")
                        st.dataframe(interview_audit, use_container_width=True)
            else:
                st.info("No feature rows exist for this interview yet. Extract AU features and import LIWC results first.")
        else:
            st.info("No combined feature file exists yet. Process at least one modality to create it.")

# ---------------------------------------------------------------------------
# Local audio processing, diarisation and audiovisual face-track association
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("Audio transcription, speaker diarisation and face-track analysis")
    st.warning(
        "All speech and video processing runs locally. Voice labels are anonymous, interview-scoped labels. "
        "The audiovisual component only proposes within-video face-track correspondences; it does not recognise "
        "a person's identity. Every automatic output requires human review."
    )
    audio_videos = _video_records()
    if audio_videos.empty:
        st.info("Register an interview in the Interview Workspace first.")
    else:
        audio_interview = st.selectbox(
            "Select interview for audio/video processing",
            audio_videos.interview_id.astype(str).tolist(),
            key="audio_interview_select",
        )
        audio_record = _get_video(audio_interview)
        audio_video_path = resolve_video_path(audio_record["local_video_path"])
        try:
            require_audio_visual_clearance(audio_record)
            st.success("Source-rights, ethics and audio/visual processing authorisation are recorded as cleared. These are researcher declarations, not independent verification.")
            av_clear = True
        except AudioWorkflowError as exc:
            st.error(str(exc))
            st.info("Update the interview's audio/visual authorisation record in the Interview Workspace only after confirming the approved consent and ethics scope.")
            av_clear = False
        st.caption(f"Video: {audio_video_path} · Exists: {audio_video_path.is_file()}")

        audio_dir = PROCESSED / "audio" / audio_interview
        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_python = ROOT / (".audio_venv/Scripts/python.exe" if os.name == "nt" else ".audio_venv/bin/python")
        st.subheader("A. Automatic speech transcription and diarisation")
        st.write(
            "Audio is extracted locally from the interview video. faster-whisper produces timestamped speech text; "
            "pyannote Community-1 estimates anonymous speaker turns. The app aligns each ASR word to a diarised "
            "speaker using temporal overlap."
        )
        if not audio_python.exists():
            st.warning("The dedicated audio environment has not been installed. Close the application and run INSTALL_AUDIO_CPU.bat in the project folder.")
        if not shutil.which("ffmpeg"):
            st.warning("FFmpeg is not available on PATH. Install FFmpeg and reopen PowerShell/Streamlit before running transcription.")
        speech_cols = st.columns(3)
        with speech_cols[0]:
            asr_model = st.selectbox("Whisper model (CPU)", ["tiny", "base", "small", "medium"], index=1, help="For a 16 GB RAM computer, begin with base. Small may improve transcription but will take longer. Verify all transcripts manually.")
        with speech_cols[1]:
            asr_language = st.text_input("Language code", value="en", help="Use 'auto' for language detection, or a code such as en, yo, fr. Recognition quality must be validated for the interview language and accent.")
        with speech_cols[2]:
            transcription_only = st.checkbox("Transcription only (skip speaker diarisation)", value=False)
        audio_duration = pd.to_numeric(pd.Series([audio_record.get("duration_seconds", "")]), errors="coerce").iloc[0]
        process_full_audio = st.checkbox("Process the full recording", value=False, key=f"asr_full_{audio_interview}")
        audio_interval_cols = st.columns(2)
        with audio_interval_cols[0]:
            audio_start_seconds = st.number_input("Audio excerpt start (seconds)", min_value=0.0, value=0.0, step=5.0, key=f"asr_start_{audio_interview}", disabled=process_full_audio)
        with audio_interval_cols[1]:
            default_audio_end = min(120.0, float(audio_duration)) if pd.notna(audio_duration) and float(audio_duration) > 0 else 120.0
            audio_end_seconds = st.number_input("Audio excerpt end (seconds)", min_value=0.1, value=max(0.1, default_audio_end), step=5.0, key=f"asr_end_{audio_interview}", disabled=process_full_audio)
        if not process_full_audio and audio_end_seconds <= audio_start_seconds:
            st.warning("The audio excerpt end time must be later than its start time.")
        if not process_full_audio and pd.notna(audio_duration) and audio_end_seconds > float(audio_duration) + 0.05:
            st.warning("The selected audio excerpt ends after the registered video duration.")
        st.caption("For the first pilot on a 16 GB CPU computer, start with a 1–2 minute excerpt and the base model. Process the full recording only after checking speed, memory use and transcript quality.")
        hf_token = ""
        if not transcription_only:
            hf_token = st.text_input(
                "Hugging Face access token (not saved by this application)",
                type="password",
                key=f"hf_token_{audio_interview}",
                help="First accept the pyannote Community-1 model conditions and create a read token. The token is passed to the local worker process only and is not written to project files.",
            )
            st.caption("Model access: https://huggingface.co/pyannote/speaker-diarization-community-1 · Token: https://huggingface.co/settings/tokens")
        if st.button("Run local transcription and diarisation", type="primary", key=f"run_audio_{audio_interview}", disabled=(not av_clear or not audio_video_path.is_file() or not audio_python.exists() or (not transcription_only and not hf_token.strip()) or (not process_full_audio and (audio_end_seconds <= audio_start_seconds or (pd.notna(audio_duration) and audio_end_seconds > float(audio_duration) + 0.05))))):
            command = [
                str(audio_python), str(ROOT / "scripts" / "audio_worker.py"),
                "--video", str(audio_video_path),
                "--output-dir", str(audio_dir),
                "--interview-id", str(audio_interview),
                "--model", asr_model,
                "--language", asr_language.strip() or "auto",
                "--start-seconds", str(0.0 if process_full_audio else float(audio_start_seconds)),
            ]
            if not process_full_audio:
                command.extend(["--end-seconds", str(float(audio_end_seconds))])
            if transcription_only:
                command.append("--transcription-only")
            worker_env = os.environ.copy()
            if hf_token.strip():
                worker_env["HF_TOKEN"] = hf_token.strip()
            else:
                worker_env.pop("HF_TOKEN", None)
            try:
                with st.spinner("Processing interview audio locally. CPU processing and first-time model downloads may take time..."):
                    completed = subprocess.run(command, cwd=str(ROOT), env=worker_env, capture_output=True, text=True, timeout=21600)
                if completed.returncode != 0:
                    st.error("Audio processing failed. Review the worker output below.")
                    st.code((completed.stderr or completed.stdout)[-8000:])
                else:
                    st.success("Audio processing completed. Review and correct the transcript and anonymous speaker assignments before importing any turns as statement drafts.")
                    st.code(completed.stdout[-4000:])
                    st.rerun()
            except subprocess.TimeoutExpired:
                st.error("Audio processing exceeded the six-hour safety limit. Try a shorter pilot clip or a smaller Whisper model.")
            except Exception as exc:
                st.error(f"Could not start the local audio worker: {exc}")

        turns_path = audio_dir / "transcript_turns.csv"
        diarization_path = audio_dir / "diarization_turns.csv"
        metadata_path = audio_dir / "audio_processing_metadata.json"
        if turns_path.exists():
            st.subheader("B. Review automatic transcript and speech turns")
            if metadata_path.exists():
                st.json(json.loads(metadata_path.read_text(encoding="utf-8")))
            turns_df = pd.read_csv(turns_path, dtype={"speaker_id": str})
            if not turns_df.empty:
                st.caption("These are speech turns, not final statement or claim boundaries. Review the transcript, timing and speaker label, then import only selected rows as pending statement drafts.")
                turns_df["import_selected"] = True
                edited_turns = st.data_editor(
                    turns_df,
                    use_container_width=True,
                    hide_index=True,
                    key=f"audio_turn_editor_{audio_interview}",
                    column_config={
                        "import_selected": st.column_config.CheckboxColumn("Import as draft"),
                        "transcript": st.column_config.TextColumn("Transcript (editable)", width="large"),
                        "speaker_id": st.column_config.TextColumn("Anonymous speaker ID (system-assigned)"),
                        "start_seconds": st.column_config.NumberColumn("Start (s)", min_value=0.0, format="%.3f"),
                        "end_seconds": st.column_config.NumberColumn("End (s)", min_value=0.0, format="%.3f"),
                    },
                    disabled=["speaker_id", "turn_id", "word_count", "speaker_assignment_status"],
                )
                selected_turns = edited_turns.loc[edited_turns.import_selected.astype(bool)].copy()
                if st.button("Import selected speech turns as pending statement drafts", key=f"import_asr_{audio_interview}", disabled=selected_turns.empty):
                    try:
                        saved_turns = edited_turns.drop(columns=["import_selected"])
                        saved_turns.to_csv(turns_path, index=False)
                        saved = import_speech_turns_as_draft_statements(
                            audio_interview, audio_record, saved_turns,
                            statements_for_interview(audio_interview),
                            selected_turn_ids=selected_turns.turn_id.astype(str).tolist(),
                        )
                        st.success("Selected ASR turns have been added as pending statement drafts. Review/segment them into atomic factual claims, correct transcript and speaker IDs, then adjudicate evidence independently.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not import ASR turns: {exc}")
            else:
                st.info("The ASR worker did not produce speech turns for this recording.")
        if diarization_path.exists():
            st.subheader("C. Anonymous diarisation turns")
            diar_df = pd.read_csv(diarization_path)
            st.dataframe(diar_df, use_container_width=True)
            st.caption("Speaker IDs such as SPK_INT001_01 identify an anonymous voice cluster in this interview only. They are not names and must not be linked across recordings without a separate, approved study protocol.")

        st.divider()
        st.subheader("D. Experimental within-video face-to-speaker candidate matching")
        st.write(
            "The app samples video frames, detects visible faces, links detections across adjacent frames using bounding-box continuity, "
            "and compares AU25/AU26 temporal mouth/jaw movement with diarised speech intervals. It ranks candidate face tracks for each "
            "anonymous voice label. This is an experimental synchrony heuristic, not a validated active-speaker recognition model."
        )
        if not diarization_path.exists() or pd.read_csv(diarization_path).empty:
            st.info("Run speaker diarisation first. Transcription-only output is not enough for face-to-speaker candidate matching.")
        else:
            face_cols = st.columns(3)
            duration_value = pd.to_numeric(pd.Series([audio_record.get("duration_seconds", "")]), errors="coerce").iloc[0]
            audio_meta_for_face = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
            diar_start_default = float(audio_meta_for_face.get("source_interval_start_seconds", 0.0) or 0.0)
            diar_end_default = audio_meta_for_face.get("source_interval_end_seconds")
            if diar_end_default is None:
                diar_duration = float(audio_meta_for_face.get("transcription", {}).get("duration_seconds", 0.0) or 0.0)
                diar_end_default = diar_start_default + diar_duration if diar_duration > 0 else None
            if diar_end_default is None:
                diar_end_default = min(60.0, float(duration_value)) if pd.notna(duration_value) and float(duration_value) > 0 else 60.0
            with face_cols[0]:
                face_start = st.number_input("Analysis start (seconds)", min_value=0.0, value=max(0.0, diar_start_default), step=1.0, key=f"face_start_{audio_interview}")
            with face_cols[1]:
                face_end = st.number_input("Analysis end (seconds)", min_value=0.1, value=max(0.1, float(diar_end_default)), step=1.0, key=f"face_end_{audio_interview}")
            with face_cols[2]:
                face_fps = st.select_slider("Face sample rate", options=[1.0, 2.0, 3.0, 4.0, 6.0, 8.0], value=4.0, key=f"face_fps_{audio_interview}")
            st.caption("For 16 GB RAM CPU processing, begin with a 30–120 second pilot excerpt at 2–4 frames/second. Higher sampling rates and longer clips increase processing time.")
            if diar_end_default is not None and (face_start < diar_start_default - 0.01 or face_end > float(diar_end_default) + 0.01):
                st.warning("The face-analysis interval extends outside the audio interval used for diarisation. Frames outside diarisation coverage will be excluded from speaker matching; use the same interval for both for the pilot.")
            av_output_dir = PROCESSED / "audiovisual" / audio_interview
            if st.button("Detect and track faces; rank diarised speaker matches", type="primary", key=f"run_face_match_{audio_interview}", disabled=(not av_clear or not audio_video_path.is_file())):
                try:
                    with st.spinner("Detecting faces and extracting AU25/AU26 synchrony features locally..."):
                        face_samples, frame_index, face_meta = extract_face_tracks(
                            audio_video_path, av_output_dir,
                            sample_fps=float(face_fps), start_seconds=float(face_start), end_seconds=float(face_end),
                        )
                        diar_df_for_match = pd.read_csv(diarization_path)
                        audio_meta_for_match = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
                        audio_start_for_match = float(audio_meta_for_match.get("source_interval_start_seconds", 0.0) or 0.0)
                        audio_end_for_match = audio_meta_for_match.get("source_interval_end_seconds")
                        if audio_end_for_match is None:
                            actual_audio_duration = float(audio_meta_for_match.get("transcription", {}).get("duration_seconds", 0.0) or 0.0)
                            audio_end_for_match = audio_start_for_match + actual_audio_duration if actual_audio_duration > 0 else None
                        if audio_end_for_match is None:
                            raise AVMatchingError("Audio-processing time coverage is unavailable. Re-run the audio worker so face/speaker matching can use the exact diarisation interval.")
                        actual_audio_duration = float(audio_meta_for_match.get("transcription", {}).get("duration_seconds", 0.0) or 0.0)
                        if actual_audio_duration > 0:
                            audio_end_for_match = min(float(audio_end_for_match), audio_start_for_match + actual_audio_duration)
                        candidates = estimate_face_speaker_candidates(
                            face_samples, frame_index, diar_df_for_match,
                            analysis_interval=(audio_start_for_match, float(audio_end_for_match)),
                        )
                        candidates_path = av_output_dir / "face_speaker_candidates.csv"
                        candidates.to_csv(candidates_path, index=False)
                        st.success(f"Face tracking finished: {face_meta['face_track_count']} ephemeral face track(s) and {len(candidates)} speaker/track candidate pair(s).")
                        st.json(face_meta)
                        st.rerun()
                except Exception as exc:
                    st.error(f"Face-track analysis failed: {exc}")
            candidates_path = av_output_dir / "face_speaker_candidates.csv"
            contact_sheet = av_output_dir / "face_track_contact_sheet.jpg"
            if contact_sheet.exists():
                st.image(str(contact_sheet), caption="Ephemeral face-track IDs for manual audiovisual correspondence review. The image contains identifiable face imagery; protect it as research data.", use_container_width=True)
            if candidates_path.exists():
                candidates = pd.read_csv(candidates_path)
                review_path = av_output_dir / "face_speaker_review.csv"
                if review_path.exists():
                    prior_review = pd.read_csv(review_path, dtype=str).fillna("")
                    if not prior_review.empty:
                        candidates = candidates.drop(columns=[c for c in ["review_status", "reviewer_notes", "reviewer"] if c in candidates.columns], errors="ignore").merge(
                            prior_review[[c for c in ["speaker_id", "face_track_id", "review_status", "reviewer_notes", "reviewer"] if c in prior_review.columns]],
                            on=["speaker_id", "face_track_id"], how="left",
                        )
                if "review_status" not in candidates:
                    candidates["review_status"] = "pending"
                else:
                    candidates["review_status"] = candidates.review_status.fillna("pending").replace("", "pending")
                if "reviewer_notes" not in candidates:
                    candidates["reviewer_notes"] = ""
                st.caption("Association score is a Pearson correlation between AU25/AU26 temporal mouth/jaw movement and a diarised speaker's speech activity. It is not a probability, identity confidence or proof that a person is speaking.")
                reviewer_id = st.text_input("Researcher/reviewer code (pseudonymous)", key=f"face_reviewer_{audio_interview}")
                reviewed_candidates = st.data_editor(
                    candidates,
                    use_container_width=True,
                    hide_index=True,
                    key=f"face_review_editor_{audio_interview}",
                    column_config={
                        "review_status": st.column_config.SelectboxColumn("Human decision", options=["pending", "confirmed", "rejected"], required=True),
                        "reviewer_notes": st.column_config.TextColumn("Review notes", width="large"),
                    },
                    disabled=[c for c in candidates.columns if c not in {"review_status", "reviewer_notes"}],
                )
                if st.button("Save human face/speaker review", key=f"save_face_review_{audio_interview}"):
                    try:
                        saved_review = save_face_speaker_review(audio_interview, reviewed_candidates, reviewer=reviewer_id)
                        st.success(f"Saved {int((saved_review.review_status == 'confirmed').sum())} confirmed face/voice correspondence(s). The associated statement rows were marked for AU extraction review.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save face/speaker review: {exc}")
                if review_path.exists():
                    confirmed_count = int((pd.read_csv(review_path).review_status.astype(str).str.lower() == "confirmed").sum())
                    st.metric("Human-confirmed speaker/face-track links", confirmed_count)

            samples_path = av_output_dir / "face_track_samples.csv"
            if samples_path.exists():
                st.subheader("E. Complete original AU45 (blink) coding where required")
                st.caption(
                    "Download the detected face-track samples, add independently coded AU45 values (0–1) and a source/coder reference, "
                    "then upload the revised CSV. Keep sample_index and face_track_id unchanged. Do not infer AU45 from AU17 or another AU."
                )
                st.download_button(
                    "Download face-track samples for AU45 coding",
                    samples_path.read_bytes(), f"{audio_interview}_face_track_samples_for_AU45.csv", "text/csv",
                    key=f"download_au45_{audio_interview}",
                )
                au45_upload = st.file_uploader(
                    "Upload face-track samples with AU45 values and AU45_coding_source",
                    type=["csv"], key=f"upload_au45_{audio_interview}",
                )
                if au45_upload is not None and st.button("Validate and save AU45 coding", key=f"save_au45_{audio_interview}"):
                    try:
                        existing_samples = pd.read_csv(samples_path)
                        coded_samples = pd.read_csv(au45_upload)
                        required_au45_columns = {"sample_index", "face_track_id", "AU45", "AU45_coding_source"}
                        if not required_au45_columns.issubset(coded_samples.columns):
                            raise ValueError(f"The uploaded CSV must contain {sorted(required_au45_columns)}.")
                        keys = ["sample_index", "face_track_id"]
                        if existing_samples.duplicated(keys).any() or coded_samples.duplicated(keys).any():
                            raise ValueError("sample_index + face_track_id must be unique in both the original and uploaded files.")
                        original_keys = set(map(tuple, existing_samples[keys].astype(str).to_numpy()))
                        uploaded_keys = set(map(tuple, coded_samples[keys].astype(str).to_numpy()))
                        if original_keys != uploaded_keys:
                            raise ValueError("The uploaded file must retain exactly the same sample_index/face_track_id rows as the original file.")
                        coded = coded_samples[keys + ["AU45", "AU45_coding_source"]].copy()
                        coded["AU45"] = pd.to_numeric(coded["AU45"], errors="coerce")
                        source_text = coded["AU45_coding_source"].astype(str).str.strip()
                        invalid_values = coded["AU45"].notna() & ((coded["AU45"] < 0) | (coded["AU45"] > 1))
                        if invalid_values.any():
                            raise ValueError("AU45 values must be between 0 and 1; use blank for not coded.")
                        if (coded["AU45"].notna() & source_text.eq("")).any():
                            raise ValueError("Every populated AU45 value must have a coder ID or validated detector/source reference.")
                        updated = existing_samples.drop(columns=["AU45", "AU45_coding_source"], errors="ignore").merge(
                            coded, on=keys, how="left", validate="one_to_one",
                        )
                        temp_path = samples_path.with_suffix(".tmp")
                        updated.to_csv(temp_path, index=False)
                        temp_path.replace(samples_path)
                        st.success(f"Saved AU45 coding for {int(updated.AU45.notna().sum())} face-track samples.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"AU45 coding import failed: {exc}")

# ---------------------------------------------------------------------------
# Pilot validation: transcript, speaker, face and feature alignment
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Pilot validation and measurement alignment")
    st.write(
        "Use this workspace on a small, cleared pilot sample before main data collection. It checks whether ASR turns, "
        "speaker labels, face-track reviews, AU features and LIWC scores align with the same statement IDs and timestamps. "
        "The report is a quality-control aid; it does not certify measurement validity."
    )
    pilot_options = _interview_options()
    if not pilot_options:
        st.info("Register and process an interview first.")
    else:
        pilot_interview = st.selectbox("Pilot interview", pilot_options, key="pilot_interview_select")
        report = build_pilot_alignment_report(pilot_interview)
        if report.empty:
            st.info("No statement segments are available for this interview.")
        else:
            summary_cols = st.columns(4)
            summary_cols[0].metric("Statements", len(report))
            summary_cols[1].metric("Mean ASR time coverage", f"{report.asr_time_coverage.mean():.1%}")
            summary_cols[2].metric("Mean AU coverage", f"{report.au_feature_coverage.mean():.1%}")
            summary_cols[3].metric("Mean LIWC coverage", f"{report.liwc_feature_coverage.mean():.1%}")
            st.subheader("A. Automated cross-modal alignment report")
            st.dataframe(report.drop(columns=["asr_hypothesis_for_review", "transcript_for_liwc"]), use_container_width=True)
            st.download_button("Download pilot alignment report", report.to_csv(index=False).encode("utf-8"), file_name=f"{pilot_interview}_pilot_alignment_report.csv", mime="text/csv")

            st.subheader("B. Human quality-control checklist")
            st.write("A researcher should listen to the audio, compare the transcript, check diarised speaker turns, visually inspect face matches, and confirm that AU/LIWC feature rows correspond to the intended statement. This checklist records review; it does not replace independent validation data.")
            pilot_review = load_pilot_review(pilot_interview, report)
            flag_cols = ["transcript_verified", "statement_boundary_verified", "speaker_diarisation_verified", "face_speaker_verified", "au_alignment_verified", "liwc_alignment_verified"]
            for col in flag_cols:
                pilot_review[col] = pilot_review[col].astype(str).str.lower().isin(["true", "1", "yes"])
            edited_pilot_review = st.data_editor(
                pilot_review,
                use_container_width=True,
                hide_index=True,
                key=f"pilot_review_editor_{pilot_interview}",
                column_config={
                    "transcript_verified": st.column_config.CheckboxColumn("Transcript checked"),
                    "statement_boundary_verified": st.column_config.CheckboxColumn("Statement boundaries checked"),
                    "speaker_diarisation_verified": st.column_config.CheckboxColumn("Speaker labels checked"),
                    "face_speaker_verified": st.column_config.CheckboxColumn("Face/speaker match checked"),
                    "au_alignment_verified": st.column_config.CheckboxColumn("AU alignment checked"),
                    "liwc_alignment_verified": st.column_config.CheckboxColumn("LIWC alignment checked"),
                    "review_notes": st.column_config.TextColumn("Notes", width="large"),
                },
            )
            if st.button("Save pilot quality-control checklist", key=f"save_pilot_review_{pilot_interview}"):
                try:
                    path = save_pilot_review(pilot_interview, edited_pilot_review)
                    st.success(f"Pilot review saved: {path}")
                except Exception as exc:
                    st.error(str(exc))
            if not edited_pilot_review.empty:
                completed = edited_pilot_review[flag_cols].astype(bool).mean().mean()
                st.metric("Mean completion across six manual checks", f"{completed:.1%}")

            st.subheader("C. Optional ASR word-error-rate check")
            st.write("Upload a manually corrected reference transcript CSV with columns `statement_id` and `reference_transcript`. The application compares it with the preserved, uncorrected ASR transcript turns overlapping each statement. Later human edits do not improve the reported ASR WER.")
            reference_transcript_file = st.file_uploader("Reference transcript CSV", type=["csv"], key=f"pilot_ref_transcript_{pilot_interview}")
            if reference_transcript_file is not None:
                try:
                    ref_df = pd.read_csv(reference_transcript_file, dtype=str)
                    if not {"statement_id", "reference_transcript"}.issubset(ref_df.columns):
                        st.error("Reference transcript CSV requires statement_id and reference_transcript columns.")
                    else:
                        wer_rows = []
                        for ref_row in ref_df.to_dict("records"):
                            matched = report.loc[report.statement_id.astype(str) == str(ref_row["statement_id"])]
                            if matched.empty:
                                continue
                            hypothesis = str(matched.iloc[0]["asr_hypothesis_for_review"])
                            wer_rows.append({"statement_id": ref_row["statement_id"], "word_error_rate": word_error_rate(ref_row["reference_transcript"], hypothesis), "reference_words": len(str(ref_row["reference_transcript"]).split()), "hypothesis": hypothesis})
                        if wer_rows:
                            wer_df = pd.DataFrame(wer_rows)
                            st.metric("Mean statement-level WER", f"{wer_df.word_error_rate.mean():.1%}")
                            st.dataframe(wer_df, use_container_width=True)
                        else:
                            st.warning("No reference transcript statement IDs matched the pilot report.")
                except Exception as exc:
                    st.error(f"Could not evaluate reference transcripts: {exc}")

            st.subheader("D. Optional diarisation error-rate approximation")
            st.write("Upload manual reference speaker turns as CSV with start_seconds, end_seconds and speaker_id. Use the same interview-relative time base. The reported metric is a diagnostic approximation on a 0.1-second grid, excludes overlapped speech and applies a 0.25-second boundary collar; use a fully specified pyannote.metrics protocol for final results.")
            reference_diarisation_file = st.file_uploader("Reference speaker-turn CSV", type=["csv"], key=f"pilot_ref_diar_{pilot_interview}")
            if reference_diarisation_file is not None:
                try:
                    ref_diar = pd.read_csv(reference_diarisation_file)
                    hyp_path = PROCESSED / "audio" / pilot_interview / "diarization_turns.csv"
                    if not hyp_path.exists():
                        st.error("No predicted diarisation-turn file exists for this interview.")
                    else:
                        hyp_diar = pd.read_csv(hyp_path)
                        pilot_video = _get_video(pilot_interview)
                        duration = float(pd.to_numeric(pd.Series([pilot_video.get("duration_seconds", 0)]), errors="coerce").fillna(0).iloc[0])
                        audio_meta_der = json.loads((PROCESSED / "audio" / pilot_interview / "audio_processing_metadata.json").read_text(encoding="utf-8")) if (PROCESSED / "audio" / pilot_interview / "audio_processing_metadata.json").exists() else {}
                        der_start = float(audio_meta_der.get("source_interval_start_seconds", 0.0) or 0.0)
                        der_end = audio_meta_der.get("source_interval_end_seconds")
                        if der_end is None:
                            der_audio_duration = float(audio_meta_der.get("transcription", {}).get("duration_seconds", 0.0) or 0.0)
                            der_end = der_start + der_audio_duration if der_audio_duration > 0 else duration
                        result_der = approximate_diarization_error_rate(
                            ref_diar, hyp_diar, duration,
                            start_seconds=der_start, end_seconds=float(der_end),
                        )
                        st.json(result_der)
                except Exception as exc:
                    st.error(f"Could not calculate diarisation approximation: {exc}")

            st.subheader("E. Optional manual face-track reference check")
            st.write("Upload a CSV with speaker_id and reference_face_track_id after an independent reviewer has labelled the visible active face. The top-ranked candidate can then be compared with that reference.")
            face_reference_file = st.file_uploader("Reference speaker-to-face-track CSV", type=["csv"], key=f"pilot_ref_face_{pilot_interview}")
            if face_reference_file is not None:
                try:
                    face_ref = pd.read_csv(face_reference_file, dtype=str)
                    candidate_path = PROCESSED / "audiovisual" / pilot_interview / "face_speaker_candidates.csv"
                    if not {"speaker_id", "reference_face_track_id"}.issubset(face_ref.columns):
                        st.error("Face reference CSV requires speaker_id and reference_face_track_id columns.")
                    elif candidate_path.exists():
                        candidate_frame = pd.read_csv(candidate_path)
                        face_summary, compared = evaluate_face_speaker_reference(face_ref, candidate_frame)
                        score_cols = st.columns(3)
                        if pd.notna(face_summary["visible_face_top1_accuracy"]):
                            score_cols[0].metric("Top-1 accuracy (visible references)", f"{face_summary['visible_face_top1_accuracy']:.1%}")
                        else:
                            score_cols[0].metric("Top-1 accuracy", "Not scoreable")
                        if pd.notna(face_summary["visible_face_candidate_coverage"]):
                            score_cols[1].metric("Candidate coverage", f"{face_summary['visible_face_candidate_coverage']:.1%}")
                        else:
                            score_cols[1].metric("Candidate coverage", "Not scoreable")
                        if pd.notna(face_summary["offscreen_or_ambiguous_abstention_accuracy"]):
                            score_cols[2].metric("Off-screen abstention", f"{face_summary['offscreen_or_ambiguous_abstention_accuracy']:.1%}")
                        else:
                            score_cols[2].metric("Off-screen abstention", "Not supplied")
                        st.json(face_summary)
                        st.dataframe(compared, use_container_width=True)
                    else:
                        st.info("Run face-track analysis first.")
                except Exception as exc:
                    st.error(f"Could not compare face-track reference labels: {exc}")

            st.subheader("F. Automated AU comparison with independent human reference coding")
            st.write(
                "For a technical measurement pilot, upload statement-level AU reference scores created independently "
                "by a trained human FACS coder. The file must contain one row per statement with statement_id, "
                "speaker_id and every configured AU column. Do not derive the reference scores from Py-Feat output."
            )
            au_reference_file = st.file_uploader(
                "Human-coded statement-level AU reference CSV",
                type=["csv"], key=f"pilot_au_reference_{pilot_interview}",
            )
            comparable_au_scale = st.checkbox(
                "The human reference AU scores and automated Py-Feat outputs use comparable numerical scales (enables MAE/RMSE)",
                value=False, key=f"pilot_au_scale_{pilot_interview}",
            )
            if au_reference_file is not None:
                try:
                    au_reference = pd.read_csv(au_reference_file, dtype={"statement_id": str, "speaker_id": str})
                    au_feature_path = PROCESSED / "au_features.csv"
                    if not au_feature_path.exists():
                        st.error("No extracted AU feature file exists. Run face-track analysis, confirm the visible face/speaker correspondence and aggregate statement AU features first.")
                    else:
                        au_extracted = pd.read_csv(au_feature_path, dtype={"statement_id": str, "speaker_id": str})
                        interview_ids = set(report.statement_id.astype(str))
                        au_extracted = au_extracted.loc[au_extracted.statement_id.astype(str).isin(interview_ids)].copy()
                        au_summary, au_metrics = compare_au_reference(
                            au_reference, au_extracted, list(CONFIG["au_features"]),
                            comparable_scale=comparable_au_scale,
                        )
                        st.json(au_summary)
                        st.dataframe(au_metrics, use_container_width=True)
                        st.download_button(
                            "Download AU reference-comparison metrics",
                            au_metrics.to_csv(index=False).encode("utf-8"),
                            file_name=f"{pilot_interview}_au_reference_comparison.csv",
                            mime="text/csv",
                        )
                except Exception as exc:
                    st.error(f"Could not compare the AU reference values: {exc}")

# ---------------------------------------------------------------------------
# Dataset validation against the local project files
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("Dataset validation")
    st.write("Validation uses the working project manifests and aligned feature file, rather than temporary uploads.")
    if st.button("Validate local research dataset", type="primary"):
        statement_path = METADATA / "statements.csv"
        feature_path = PROCESSED / "features.csv"
        report = validate_project(statement_path, feature_path)
        if report["issues"]:
            st.error("Validation issues require attention")
            for issue in report["issues"]:
                st.write(f"• {issue}")
        else:
            st.success("No structural validation errors were detected in the current manifests.")
        if report["warnings"]:
            st.warning("Coverage warnings")
            for warning in report["warnings"]:
                st.write(f"• {warning}")
        st.json(report)
    manifest = load_statements()
    st.metric("Registered statement segments", len(manifest))
    if not manifest.empty:
        st.dataframe(manifest, use_container_width=True)
    st.info("Structural validity does not establish annotation accuracy, evidence sufficiency, ethics approval, consent, source rights or LIWC licensing. Those require human review.")

# ---------------------------------------------------------------------------
# Training is based on persisted project files, not manually uploaded files
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Primary model training: Motive-Driven M2RF")
    st.success(
        "The main purpose of this application is to train and evaluate one three-class M2RF task: "
        "Truth, Intentional Lie and Uncertain/non-deliberate falsehood. Supporting binary and evidence-status "
        "experiments are available separately and are not the primary M2RF output."
    )
    st.markdown("**The only three primary M2RF prediction classes**")
    st.dataframe(pd.DataFrame([
        {"M2RF class": "Truth", "Required output": "Predicted Truth", "Training meaning": "Factually verified as true"},
        {"M2RF class": "Intentional Lie", "Required output": "Predicted Lie", "Training meaning": "Verified falsehood with independent evidence of deliberate intent"},
        {"M2RF class": "Uncertain / non-deliberate falsehood", "Required output": "Predicted Uncertain", "Training meaning": "Verified falsehood with independent evidence of a non-deliberate error"},
    ]), use_container_width=True, hide_index=True)
    st.caption(
        "Motive unresolved is an internal review status, not a fourth class. It is retained for research audit "
        "but excluded from M2RF supervised training. A false statement alone does not establish intentional lying."
    )

    statement_path = METADATA / "statements.csv"
    feature_path = PROCESSED / "features.csv"
    statements = load_statements()
    features = pd.read_csv(feature_path) if feature_path.exists() else pd.DataFrame()
    if statements.empty:
        st.info("Register an interview and save timestamped statement records before training.")
    else:
        st.metric("Statements in the research project", len(statements))
        if not features.empty:
            st.metric("Statements with at least one extracted feature record", len(features))
        st.write(
            "The primary experiment uses the original 17 FACS Action Units plus 18 configured LIWC fields "
            "(35 fused inputs). It compares the M2RF Random Forest against multiclass RBF-SVM, XGBoost, "
            "CatBoost and LightGBM using the same participant-grouped evaluation design."
        )
        train_m2rf_clicked = st.button(
            "Train primary M2RF + four multiclass benchmarks",
            type="primary", disabled=features.empty, use_container_width=True,
        )
        if train_m2rf_clicked:
            try:
                with st.spinner("Training the primary three-class M2RF and four comparators. Ten-fold participant-grouped tuning may take time on CPU..."):
                    result = train_m2rf_motive_benchmark(statement_path, feature_path)
                if result.get("status") == "completed_with_benchmark_results":
                    st.success("Primary M2RF benchmark completed for the algorithms shown as trained.")
                else:
                    st.warning(result.get("reason", "M2RF training could not be completed with the available data."))
                if result.get("algorithms"):
                    metric_rows = []
                    class_rows = []
                    official_classes = ["Predicted Truth", "Predicted Lie", "Predicted Uncertain"]
                    for algorithm_name, algorithm_result in result["algorithms"].items():
                        metrics = algorithm_result.get("metrics", {})
                        metric_rows.append({
                            "Algorithm": algorithm_name.replace("_", " ").title(),
                            "Status": algorithm_result.get("status", "not run"),
                            "Accuracy": metrics.get("accuracy"),
                            "Balanced accuracy": metrics.get("balanced_accuracy"),
                            "Macro precision": metrics.get("macro_precision"),
                            "Macro recall": metrics.get("macro_recall"),
                            "Macro F1": metrics.get("macro_f1"),
                            "Weighted F1": metrics.get("weighted_f1"),
                            "Grouped CV macro F1": algorithm_result.get("grouped_cv_macro_f1"),
                            "Issue": algorithm_result.get("reason", ""),
                        })
                        per_class = metrics.get("per_class", {})
                        for class_name in official_classes:
                            values = per_class.get(class_name, {})
                            if values:
                                class_rows.append({
                                    "Algorithm": algorithm_name.replace("_", " ").title(),
                                    "M2RF class": class_name,
                                    "Precision": values.get("precision"),
                                    "Recall": values.get("recall"),
                                    "F1-score": values.get("f1-score"),
                                    "Support": values.get("support"),
                                })
                    st.subheader("Primary five-algorithm M2RF comparison")
                    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
                    st.subheader("Primary M2RF class-level results")
                    st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)
                    report_payload = {
                        "report_type": "primary_m2rf_three_class_report",
                        "official_prediction_classes": official_classes,
                        "target_definition": result.get("target_definition", "Truth / Intentional Lie / Uncertain non-deliberate falsehood"),
                        "split_protocol": result.get("split_protocol"),
                        "inner_cv_protocol": result.get("inner_cv_protocol"),
                        "train_statement_count": result.get("train_statement_count"),
                        "test_statement_count": result.get("test_statement_count"),
                        "train_participant_count": result.get("train_participant_count"),
                        "test_participant_count": result.get("test_participant_count"),
                        "algorithms": result.get("algorithms", {}),
                        "interpretation_warning": result.get("interpretation_warning"),
                    }
                    st.download_button(
                        "Download primary M2RF evaluation report (JSON)",
                        json.dumps(report_payload, indent=2).encode("utf-8"),
                        "M2RF_primary_three_class_evaluation_report.json", "application/json",
                    )
                with st.expander("Technical diagnostics for the primary M2RF run"):
                    st.json(result)
            except Exception as exc:
                st.error(f"M2RF benchmark could not be completed: {exc}")

    with st.expander("Optional supporting experiments — separate from primary M2RF"):
        st.info(
            "The four non-Random-Forest M2RF algorithms are benchmark comparators. The binary and factual evidence-status "
            "classifiers are supporting experiments. None replaces the primary Random Forest M2RF, and their "
            "predictions/reports must be kept separate from primary M2RF results."
        )
        support_cols = st.columns(2)
        with support_cols[0]:
            train_binary_clicked = st.button("Train supporting binary models (Truth / Falsehood)", disabled=features.empty, use_container_width=True)
        with support_cols[1]:
            train_three_clicked = st.button("Train supporting evidence-status RF (Truth / Falsehood / Indeterminate)", disabled=features.empty, use_container_width=True)
        if train_binary_clicked:
            try:
                with st.spinner("Training supporting binary models..."):
                    result = train_all(statement_path, feature_path)
                st.success("Supporting binary experiment completed.")
                with st.expander("Binary experiment results", expanded=True):
                    st.json(result)
            except Exception as exc:
                st.error(f"Supporting binary training could not be completed: {exc}")
        if train_three_clicked:
            try:
                with st.spinner("Training the supporting factual evidence-status Random Forest..."):
                    result = train_three_class_random_forest(statement_path, feature_path)
                if result.get("status") == "completed_with_variant_results":
                    st.success("Supporting evidence-status experiment completed.")
                else:
                    st.warning(result.get("reason", "Supporting evidence-status model could not be trained."))
                with st.expander("Evidence-status experiment results", expanded=True):
                    st.json(result)
            except Exception as exc:
                st.error(f"Supporting evidence-status training could not be completed: {exc}")

    summary_path = ROOT / "results" / "evaluation_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        primary_summary = summary.get("m2rf_motive_multiclass_benchmark")
        if primary_summary:
            st.subheader("Latest saved primary M2RF report")
            st.caption("This primary report contains only Truth, Intentional Lie and Uncertain as its target classes.")
            st.json(primary_summary)
            st.download_button(
                "Download saved primary M2RF report (JSON)",
                json.dumps(primary_summary, indent=2).encode("utf-8"),
                "M2RF_saved_primary_evaluation_report.json", "application/json",
            )
        supporting_summary = {key: value for key, value in summary.items() if key != "m2rf_motive_multiclass_benchmark"}
        if supporting_summary:
            with st.expander("Saved supporting experiment reports", expanded=False):
                st.json(supporting_summary)
                st.download_button(
                    "Download supporting experiment reports (JSON)",
                    json.dumps(supporting_summary, indent=2).encode("utf-8"),
                    "M2RF_supporting_experiment_reports.json", "application/json",
                )

# ---------------------------------------------------------------------------
# Automated feature-to-model prediction; no manual numeric entry
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Primary M2RF prediction: Truth, Lie or Uncertain")
    st.warning(
        "Predictions are exploratory research outputs based on extracted features. They do not establish a person's "
        "honesty, intention, credibility, guilt or deception and must never be used for consequential decisions."
    )
    all_model_files = list((ROOT / "models").glob("*.joblib"))
    m2rf_model_files, supporting_model_files = split_model_paths(all_model_files)
    features_path = PROCESSED / "features.csv"
    statements = load_statements()
    selected_model_path = None
    selected_model_is_primary = False

    if not all_model_files:
        st.info("No trained model bundles were found. Train the primary M2RF model first.")
    elif not features_path.exists() or statements.empty:
        st.info("The local feature file or statement manifest is not available yet. Complete interview processing first.")
    else:
        if m2rf_model_files:
            st.subheader("Primary model — M2RF")
            st.markdown("**Official outputs:** Predicted Truth · Predicted Lie · Predicted Uncertain")
            default_index = 0  # Random Forest is ordered first by the model registry.
            selected_model_path = st.selectbox(
                "Select the trained primary M2RF Random Forest model",
                m2rf_model_files,
                index=default_index,
                format_func=lambda path: path.stem,
                key="primary_m2rf_prediction_model",
            )
            selected_model_is_primary = True
        else:
            st.warning("No trained primary M2RF bundle is available. Train M2RF in Model training & evaluation before using the primary prediction workflow.")

        if supporting_model_files:
            with st.expander("Optional benchmark comparators and supporting predictions — not primary M2RF outputs", expanded=False):
                st.caption("The four non-Random-Forest M2RF algorithms are benchmark comparators using the same three motive classes, not the primary M2RF model. Binary and evidence-status models answer different supporting research questions. All are displayed and reported separately from primary Random Forest M2RF predictions.")
                use_supporting_model = st.checkbox("Select a supporting model instead of the primary M2RF", value=False, key="use_supporting_prediction_model")
                if use_supporting_model:
                    selected_model_path = st.selectbox(
                        "Select supporting experiment model",
                        supporting_model_files,
                        format_func=lambda path: path.stem,
                        key="supporting_prediction_model",
                    )
                    selected_model_is_primary = False

        if selected_model_path is not None:
            feature_table = pd.read_csv(features_path, dtype={"statement_id": str, "speaker_id": str})
            model_bundle = joblib.load(selected_model_path)
            bundle_is_primary = is_primary_m2rf_bundle(model_bundle)
            if selected_model_is_primary and not bundle_is_primary:
                st.error("The selected bundle is not a primary M2RF model. Select a file from the primary M2RF list.")
            elif not selected_model_is_primary and bundle_is_primary:
                st.error("A primary M2RF bundle cannot be run through the supporting experiment selector.")
            else:
                required_features = list(model_bundle["feature_names"])
                if bundle_is_primary:
                    st.caption(f"Primary M2RF Random Forest · Feature variant: {model_bundle['variant']} · Required features: {len(required_features)}")
                else:
                    st.caption(f"Supporting experiment: {model_bundle.get('model_type', 'legacy')} · Model: {model_bundle['model_name']} · Variant: {model_bundle['variant']}")
                statement_choices = statements[["statement_id", "interview_id", "speaker_id", "transcript"]].copy()
                statement_choices["display"] = statement_choices.apply(
                    lambda row: f"{row.statement_id} · {row.interview_id} · {row.speaker_id} · {str(row.transcript)[:75]}", axis=1
                )
                selected_display = st.selectbox("Select a processed statement", statement_choices.display.tolist())
                selected_sid = statement_choices.loc[statement_choices.display == selected_display, "statement_id"].iloc[0]
                feature_row = feature_table.loc[feature_table.statement_id.astype(str) == str(selected_sid)]
                if feature_row.empty:
                    st.error("No extracted feature record exists for this statement. Process its interview and import the LIWC output first.")
                else:
                    record = feature_row.iloc[0]
                    missing_columns = [name for name in required_features if name not in feature_row.columns]
                    if missing_columns:
                        st.error(f"The feature file does not contain all model-required columns: {missing_columns}")
                    else:
                        row_values = {name: pd.to_numeric(pd.Series([record[name]]), errors="coerce").iloc[0] for name in required_features}
                        coverage = sum(pd.notna(value) for value in row_values.values()) / max(len(row_values), 1)
                        st.metric("Available model-feature coverage", f"{coverage:.1%}")
                        st.dataframe(pd.DataFrame([row_values]), use_container_width=True)
                        min_coverage = float(CONFIG.get("minimum_prediction_feature_fraction", 0.8))
                        if coverage < min_coverage:
                            st.error(f"Prediction is blocked because feature coverage ({coverage:.1%}) is below the configured minimum ({min_coverage:.0%}). Do not replace missing features with zeros.")
                        else:
                            if coverage < 1.0:
                                st.warning("Some feature values are missing. The trained pipeline may impute them; inspect source quality before interpreting the output.")
                            margin = st.slider("Low-score-separation caution threshold (uncalibrated scores)", 0.0, 0.5, float(CONFIG.get("default_abstain_margin", 0.1)), 0.01)
                            if st.button("Run selected statement prediction", type="primary"):
                                try:
                                    result = predict(selected_model_path, row_values, abstain_margin=margin)
                                    save_model_prediction(str(selected_sid), result)
                                    display_label = result.get("predicted_class_display", result.get("predicted_class", ""))
                                    if bundle_is_primary:
                                        st.subheader("Primary M2RF result")
                                        if not validate_primary_m2rf_prediction(display_label):
                                            st.error(f"The selected bundle returned an invalid primary M2RF class: {display_label}")
                                        elif display_label == "Predicted Truth":
                                            st.success("M2RF RESULT: PREDICTED TRUTH")
                                        elif display_label == "Predicted Lie":
                                            st.error("M2RF RESULT: PREDICTED LIE")
                                        elif display_label == "Predicted Uncertain":
                                            st.warning("M2RF RESULT: PREDICTED UNCERTAIN")
                                    else:
                                        st.subheader("Benchmark / supporting result — not the primary M2RF Random Forest output")
                                        st.info(f"BENCHMARK / SUPPORTING MODEL OUTPUT: {display_label}")
                                    if result.get("abstain"):
                                        st.warning("LOW MODEL-SCORE SEPARATION: treat the selected class cautiously and seek human review. The predicted class is retained; this warning is not a fourth class or a substitute for Predicted Uncertain.")
                                    st.json(result)
                                    st.caption("Model scores are uncalibrated. They do not represent the probability that a person is truthful, lying or intentionally deceptive.")
                                except (ResearchDataError, ValueError) as exc:
                                    st.error(str(exc))

# ---------------------------------------------------------------------------
# Evidence adjudication workspace and research export
# ---------------------------------------------------------------------------
with tabs[7]:
    st.header("Factual evidence adjudication and research report")
    st.info("This editor preserves the earlier direct-adjudication workflow for legacy records and administrative corrections. For new study annotations, use the Independent review & reliability tab: multi-reviewer resolution is required before a record is eligible for the experimental primary M2RF. Evidence labels are not model predictions, and a false factual claim does not by itself establish intentional deception.")
    all_statements = load_statements()
    if all_statements.empty:
        st.info("No statement records are available yet. Create statement segments in the Interview workspace first.")
    else:
        total = len(all_statements)
        adjudicated_mask = all_statements.annotation_status.astype(str).str.lower().eq("adjudicated")
        adjudicated_statements = all_statements.loc[adjudicated_mask]
        counts = adjudicated_statements.label.astype(str).value_counts()
        summary_cols = st.columns(3)
        for col, label, title in zip(summary_cols, ["verified_truth", "verified_falsehood", "indeterminate"], ["TRUTH (T)", "FALSEHOOD (F)", "INDETERMINATE (I)"]):
            n = int(counts.get(label, 0))
            col.metric(title, n, f"{n/max(len(adjudicated_statements),1):.1%} of adjudicated")
        pending_count = total - len(adjudicated_statements)
        st.caption(f"Factual evidence audit only — not the primary M2RF prediction classes. Total statements: {total} · Adjudicated: {len(adjudicated_statements)} · Pending / under review: {pending_count}. The primary M2RF model is trained separately on adjudicated Truth, Intentional Lie and Uncertain/non-deliberate falsehood motive labels.")
        fields = ["statement_id", "interview_id", "speaker_id", "transcript", "label", "annotation_status", "evidence_id", "evidence_source", "evidence_justification", "reviewer_decision", "reviewer_id", "adjudicated_at", "include_for_training"]
        edit = all_statements.reindex(columns=fields).copy()
        edit["include_for_training"] = edit.include_for_training.astype(str).str.lower().isin(["true", "1", "yes"])
        with st.form("evidence_adjudication_form"):
            adjudicated = st.data_editor(edit, use_container_width=True, hide_index=True, num_rows="fixed", column_config={
                "label": st.column_config.SelectboxColumn("Evidence status", options=["verified_truth", "verified_falsehood", "indeterminate"], required=True),
                "annotation_status": st.column_config.SelectboxColumn("Review status", options=["pending", "annotated", "adjudicated"], required=True),
                "include_for_training": st.column_config.CheckboxColumn("Include in binary training"),
                "transcript": st.column_config.TextColumn("Statement / atomic claim", width="large"),
                "evidence_source": st.column_config.TextColumn("Evidence source / citation", width="large"),
                "evidence_justification": st.column_config.TextColumn("Justification", width="large"),
                "reviewer_decision": st.column_config.SelectboxColumn("Reviewer decision", options=["", "accept_truth", "accept_falsehood", "retain_indeterminate", "return_for_review"]),
            })
            save_adjudication = st.form_submit_button("Save evidence adjudication", type="primary")
        if save_adjudication:
            try:
                saved = save_evidence_adjudication(adjudicated)
                st.success("Evidence adjudication saved. Existing trained models were invalidated; retrain before making new predictions.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        st.subheader("Exportable research report")
        report = all_statements.copy()
        report["evidence_status_display"] = report.label.map({"verified_truth": "TRUTH (T)", "verified_falsehood": "FALSEHOOD (F)", "indeterminate": "INDETERMINATE (I)"}).fillna("PENDING")
        report.loc[report.annotation_status.astype(str).str.lower().ne("adjudicated"), "evidence_status_display"] = "PENDING / UNDER REVIEW"
        prediction_path = PROCESSED / "model_predictions.csv"
        supporting_predictions = pd.DataFrame()
        if prediction_path.exists():
            predictions = pd.read_csv(prediction_path, dtype=str, keep_default_na=False)
            is_motive_benchmark = predictions.model_type.astype(str).eq("m2rf_motive_multiclass_benchmark") if "model_type" in predictions.columns else pd.Series(False, index=predictions.index)
            is_primary_rf = is_motive_benchmark & predictions.model_name.astype(str).eq("random_forest") if "model_name" in predictions.columns else pd.Series(False, index=predictions.index)
            primary_predictions = predictions.loc[is_primary_rf].copy()
            comparator_predictions = predictions.loc[is_motive_benchmark & ~is_primary_rf].copy()
            supporting_predictions = predictions.loc[~is_motive_benchmark].copy()
            # The primary statement report joins only motive-driven M2RF outputs.
            if not primary_predictions.empty:
                latest = primary_predictions.sort_values("prediction_timestamp_utc").drop_duplicates("statement_id", keep="last")
                keep_prediction_cols = [c for c in ["statement_id", "predicted_class", "predicted_class_display", "model_type", "abstain", "prediction_warning", "model_variant", "model_name", "scores_uncalibrated_json", "prediction_timestamp_utc"] if c in latest.columns]
                report = report.merge(latest[keep_prediction_cols], on="statement_id", how="left")
            else:
                for column in ["predicted_class", "predicted_class_display", "model_type", "abstain", "prediction_warning", "model_variant", "model_name", "scores_uncalibrated_json", "prediction_timestamp_utc"]:
                    report[column] = ""
        else:
            report["predicted_class"] = "not_recorded"
            report["predicted_class_display"] = "not_recorded"
            report["model_type"] = ""
            report["abstain"] = ""
            report["prediction_warning"] = ""
            report["model_variant"] = ""
            report["model_name"] = ""
            report["scores_uncalibrated_json"] = ""
            report["prediction_timestamp_utc"] = ""
        report["model_prediction_note"] = "Model predictions are separate from evidence labels; scores are uncalibrated and do not establish intent."
        st.download_button("Download statement evidence + primary M2RF report (CSV)", report.to_csv(index=False).encode("utf-8-sig"), "statement_evidence_and_primary_M2RF_report.csv", "text/csv")
        if prediction_path.exists():
            primary_export = predictions.loc[
                predictions.model_type.astype(str).eq("m2rf_motive_multiclass_benchmark")
                & predictions.model_name.astype(str).eq("random_forest")
            ].copy() if {"model_type", "model_name"}.issubset(predictions.columns) else pd.DataFrame()
            if not primary_export.empty:
                allowed_outputs = {"Predicted Truth", "Predicted Lie", "Predicted Uncertain"}
                unexpected_outputs = sorted(set(primary_export.predicted_class_display.astype(str)) - allowed_outputs)
                if unexpected_outputs:
                    st.warning("Historical primary-model rows with non-M2RF labels are excluded from the clean primary export: " + ", ".join(unexpected_outputs))
                primary_export = primary_export.loc[primary_export.predicted_class_display.astype(str).isin(allowed_outputs)]
                st.download_button("Download primary Random Forest M2RF prediction history (three classes only)", primary_export.to_csv(index=False).encode("utf-8-sig"), "primary_M2RF_random_forest_prediction_history.csv", "text/csv")
            if not comparator_predictions.empty or not supporting_predictions.empty:
                with st.expander("Optional comparator and supporting prediction exports", expanded=False):
                    if not comparator_predictions.empty:
                        st.download_button("Download four M2RF benchmark comparator predictions", comparator_predictions.to_csv(index=False).encode("utf-8-sig"), "M2RF_benchmark_comparator_prediction_history.csv", "text/csv")
                    if not supporting_predictions.empty:
                        st.download_button("Download supporting binary / evidence-status predictions", supporting_predictions.to_csv(index=False).encode("utf-8-sig"), "supporting_experiment_prediction_history.csv", "text/csv")
        st.download_button("Download status summary (JSON)", json.dumps({"total_statements": total, "adjudicated_statements": int(len(adjudicated_statements)), "pending_or_under_review": int(pending_count), "statuses": {k: {"count": int(counts.get(k, 0)), "percentage_of_adjudicated": round(float(counts.get(k, 0))/max(len(adjudicated_statements),1)*100, 2)} for k in ["verified_truth", "verified_falsehood", "indeterminate"]}, "primary_m2rf_training": "Exactly three classes: Truth, Intentional Lie, and Uncertain/non-deliberate falsehood. Motive-unresolved cases are excluded.", "supporting_evidence_status_experiment": "Optional separate experiment: Truth, Falsehood and Indeterminate. Never report as primary M2RF."}, indent=2).encode("utf-8"), "evidence_status_summary.json", "application/json")


# ---------------------------------------------------------------------------
# Independent reviewer annotations, reliability and disagreement resolution
# ---------------------------------------------------------------------------
with tabs[8]:
    st.header("Independent reviewer annotation and reliability")
    st.info(
        "Each reviewer must assess the statement independently before seeing or discussing other reviewers' decisions. "
        "Reviewer IDs are local research profiles, not authenticated user accounts; this application does not enforce access control or prevent one person from entering another reviewer's ID."
    )
    all_statements = load_statements()
    annotation_history = load_reviewer_annotations()
    resolution_history = load_adjudication_resolutions()
    if all_statements.empty:
        st.info("Create statement records in the Interview workspace before starting independent review.")
    else:
        current_ratings = latest_ratings(annotation_history) if not annotation_history.empty else annotation_history
        distinct_reviewers = int(current_ratings.reviewer_id.nunique()) if not current_ratings.empty else 0
        resolved_count = int(all_statements.get("final_adjudication_status", pd.Series("", index=all_statements.index)).astype(str).eq("resolved").sum())
        metric_cols = st.columns(4)
        metric_cols[0].metric("Statements", len(all_statements))
        metric_cols[1].metric("Reviewer profiles", distinct_reviewers)
        metric_cols[2].metric("Independent ratings", len(annotation_history))
        metric_cols[3].metric("Resolved cases", resolved_count)

        st.subheader("A. Submit an independent statement rating")
        st.caption("Submit one reviewer rating at a time. Re-submissions are retained as history; reliability uses the latest rating per reviewer and statement.")
        statement_options = all_statements[["statement_id", "interview_id", "speaker_id", "transcript"]].copy()
        statement_options["display"] = statement_options.apply(
            lambda r: f"{r.statement_id} · {r.interview_id} · {r.speaker_id} · {str(r.transcript)[:90]}", axis=1
        )
        selected_review_display = st.selectbox("Statement for independent review", statement_options.display.tolist(), key="independent_review_statement")
        selected_review_sid = str(statement_options.loc[statement_options.display == selected_review_display, "statement_id"].iloc[0])
        selected_statement = all_statements.loc[all_statements.statement_id.astype(str) == selected_review_sid].iloc[0]
        st.markdown(f"**Statement:** {selected_statement.transcript}")
        st.caption(f"{selected_review_sid} · Speaker {selected_statement.speaker_id} · Interview {selected_statement.interview_id}")
        with st.form("independent_reviewer_annotation_form", clear_on_submit=True):
            reviewer_id = st.text_input("Reviewer ID / pseudonymous profile", placeholder="REV01")
            reviewer_label = st.selectbox("Independent factual evidence status", ["verified_truth", "verified_falsehood", "indeterminate"], format_func=lambda x: {"verified_truth": "Truth (T)", "verified_falsehood": "Falsehood (F)", "indeterminate": "Indeterminate / unverifiable (I)"}[x])
            reviewer_motive_label = st.selectbox(
                "Independent motive assessment for the M2RF experiment",
                ["truth", "intentional_lie", "uncertain_unintentional_falsehood", "motive_unresolved"],
                format_func=lambda x: {
                    "truth": "Truth — factual claim supported",
                    "intentional_lie": "Intentional Lie — false claim with independent evidence of deliberate intent",
                    "uncertain_unintentional_falsehood": "Uncertain — false claim with independent evidence supporting a non-deliberate error",
                    "motive_unresolved": "Motive unresolved — insufficient evidence about intention (exclude from M2RF training)",
                }[x],
                help="Do not infer intention from facial movements, LIWC features, nervousness, denial or conviction alone. Use independent contextual evidence.",
            )
            review_motive_justification = st.text_area("Independent evidence supporting the motive assessment", height=90)
            review_motive_evidence_reference = st.text_input("Separate motive-evidence source/reference (required for Lie or Uncertain)", placeholder="e.g. corroborated communication, contemporaneous record, documented correction")
            review_evidence_id = st.text_input("Evidence record ID", placeholder="EVID-ST001-01")
            review_evidence_source = st.text_input("Evidence source / citation", placeholder="Document, dataset, official record or other verifiable source")
            review_evidence_justification = st.text_area("Reason for the independent rating", height=100)
            review_notes = st.text_area("Additional reviewer notes (optional)", height=70)
            confirm_independent = st.checkbox("I confirm that I have made this rating independently and have not viewed or discussed other reviewers' ratings.")
            submit_rating = st.form_submit_button("Save independent reviewer rating", type="primary")
        if submit_rating:
            try:
                if not confirm_independent:
                    raise ProjectWorkflowError("Confirm independent assessment before saving this reviewer rating.")
                save_reviewer_annotation(
                    statement_id=selected_review_sid, reviewer_id=reviewer_id, label=reviewer_label,
                    evidence_id=review_evidence_id, evidence_source=review_evidence_source,
                    evidence_justification=review_evidence_justification, reviewer_notes=review_notes,
                    motive_label=reviewer_motive_label, motive_justification=review_motive_justification,
                    motive_evidence_reference=review_motive_evidence_reference,
                )
                st.success("Independent rating saved. Previous submissions remain in the audit history.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        statement_reviews = current_ratings.loc[current_ratings.statement_id.astype(str) == selected_review_sid] if not current_ratings.empty else pd.DataFrame()
        st.caption(f"Independent ratings stored for this statement: {statement_reviews.reviewer_id.nunique() if not statement_reviews.empty else 0}. Individual labels remain hidden during the independent review phase.")
        adjudicator_view = st.checkbox(
            "I am the designated adjudicator and the independent annotation phase is closed; reveal reviewer ratings, reliability and disagreement details.",
            value=False,
            help="This is a workflow declaration, not access control. The research team must restrict this view to the authorised adjudicator after independent ratings are locked."
        )

        st.divider()
        st.subheader("B. Inter-rater reliability")
        if not adjudicator_view:
            st.info("Reliability outputs and reviewer-level ratings are hidden until the independent annotation phase is closed and the designated adjudicator opens the review view.")
        elif annotation_history.empty:
            st.info("Reliability statistics will appear after independent reviewer ratings have been collected.")
        else:
            reliability = calculate_reliability(annotation_history)
            rel_cols = st.columns(3)
            rel_cols[0].metric("Agreement measure", reliability.get("measure") or "Not available")
            coefficient = reliability.get("coefficient")
            rel_cols[1].metric("Coefficient", f"{coefficient:.3f}" if coefficient is not None else "Not estimable")
            agreement = reliability.get("percent_exact_agreement")
            rel_cols[2].metric("Exact agreement", f"{agreement:.1f}%" if agreement is not None else "Not estimable")
            st.caption(
                f"Reviewers: {reliability.get('reviewer_count', 0)} · Statements with at least two ratings: "
                f"{reliability.get('complete_statement_count', 0)} · Statements rated: {reliability.get('statement_count', 0)}"
            )
            st.write(reliability.get("interpretation", ""))
            st.json(reliability)
            st.caption("With exactly two reviewers, the app reports Cohen's kappa on statements rated by both. With three or more reviewer profiles, it reports nominal Krippendorff's alpha, allowing missing ratings. These are descriptive estimates and should be interpreted with sample size and category prevalence.")
            st.markdown("**Motive-annotation reliability (separate from factual evidence reliability)**")
            st.caption("Motive agreement includes 'motive unresolved' as an annotation outcome so reviewer disagreement about whether intent can be established is measured. Motive-unresolved is not a fourth M2RF model target and is excluded from model training.")
            if "motive_label" in annotation_history.columns:
                motive_history = annotation_history.copy()
                motive_history["label"] = motive_history["motive_label"]
                motive_history = motive_history.loc[motive_history.label.isin(["truth", "intentional_lie", "uncertain_unintentional_falsehood", "motive_unresolved"])]
                if not motive_history.empty:
                    motive_rel = calculate_reliability(
                        motive_history,
                        valid_labels=["truth", "intentional_lie", "uncertain_unintentional_falsehood", "motive_unresolved"],
                    )
                    motive_cols = st.columns(3)
                    motive_cols[0].metric("Motive agreement measure", motive_rel.get("measure") or "Not available")
                    motive_cols[1].metric("Motive coefficient", f"{motive_rel['coefficient']:.3f}" if motive_rel.get("coefficient") is not None else "Not estimable")
                    motive_cols[2].metric("Motive exact agreement", f"{motive_rel['percent_exact_agreement']:.1f}%" if motive_rel.get("percent_exact_agreement") is not None else "Not estimable")
                else:
                    st.caption("No resolved motive-category ratings are available for reliability calculation yet.")
            pivot = current_ratings.pivot(index="statement_id", columns="reviewer_id", values="label")
            disagreement_mask = (pivot.notna().sum(axis=1) >= 2) & (pivot.nunique(axis=1, dropna=True) > 1)
            disagreements = pivot.loc[disagreement_mask].reset_index()
            st.markdown("**Statements with reviewer disagreement**")
            if disagreements.empty:
                st.caption("No disagreements are present among the latest factual evidence ratings currently recorded.")
            else:
                st.dataframe(disagreements, use_container_width=True, hide_index=True)
            st.markdown("**Motive-label disagreements (separate from factual evidence disagreements)**")
            if "motive_label" in annotation_history.columns:
                motive_latest_source = annotation_history.copy()
                motive_latest_source["label"] = motive_latest_source["motive_label"]
                motive_latest_source = motive_latest_source.loc[motive_latest_source["label"].isin(["truth", "intentional_lie", "uncertain_unintentional_falsehood", "motive_unresolved"])]
                motive_latest = latest_ratings(motive_latest_source, valid_labels=["truth", "intentional_lie", "uncertain_unintentional_falsehood", "motive_unresolved"])
                if not motive_latest.empty:
                    motive_pivot = motive_latest.pivot(index="statement_id", columns="reviewer_id", values="label")
                    motive_disagreement_mask = (motive_pivot.notna().sum(axis=1) >= 2) & (motive_pivot.nunique(axis=1, dropna=True) > 1)
                    motive_disagreements = motive_pivot.loc[motive_disagreement_mask].reset_index()
                    if motive_disagreements.empty:
                        st.caption("No motive-label disagreements are present among the latest reviewer ratings.")
                    else:
                        st.dataframe(motive_disagreements, use_container_width=True, hide_index=True)
            st.subheader("Latest independent ratings for the selected statement")
            if statement_reviews.empty:
                st.caption("No reviewer has submitted a rating for this statement yet.")
            else:
                st.dataframe(statement_reviews[[c for c in ["reviewer_id", "label", "motive_label", "motive_justification", "motive_evidence_reference", "evidence_id", "evidence_source", "evidence_justification", "annotation_timestamp_utc"] if c in statement_reviews.columns]], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("C. Disagreement resolution and final adjudication")
        if not adjudicator_view:
            st.warning("The adjudicator-only view must be opened after independent ratings are complete.")
        elif len(statement_reviews) < 2 or statement_reviews.reviewer_id.nunique() < 2:
            st.warning("Select a statement with at least two distinct independent reviewer ratings to resolve a case.")
        else:
            labels_seen = sorted(statement_reviews.label.astype(str).unique().tolist())
            if len(labels_seen) > 1:
                st.warning("Reviewers disagree on this statement. A documented adjudication decision is required before model training.")
            else:
                st.success(f"The latest reviewer ratings agree: {labels_seen[0]}. An adjudicator must still confirm the final research label.")
            with st.form("disagreement_resolution_form"):
                resolution_status = st.selectbox("Resolution outcome", ["resolved", "unresolved"], format_func=lambda x: "Resolved — final label approved" if x == "resolved" else "Unresolved — retain as pending / excluded")
                final_label = st.selectbox("Final adjudicated factual evidence status", ["verified_truth", "verified_falsehood", "indeterminate"], index=2 if len(labels_seen) > 1 else ["verified_truth", "verified_falsehood", "indeterminate"].index(labels_seen[0]), format_func=lambda x: {"verified_truth": "Truth (T)", "verified_falsehood": "Falsehood (F)", "indeterminate": "Indeterminate / unverifiable (I)"}[x])
                final_motive_label = st.selectbox(
                    "Final motive adjudication for M2RF",
                    ["truth", "intentional_lie", "uncertain_unintentional_falsehood", "motive_unresolved"],
                    format_func=lambda x: {
                        "truth": "Truth",
                        "intentional_lie": "Intentional Lie",
                        "uncertain_unintentional_falsehood": "Uncertain / non-deliberate falsehood",
                        "motive_unresolved": "Motive unresolved — exclude from M2RF training",
                    }[x],
                )
                motive_resolution_method = st.selectbox("Motive resolution method", ["independent_contextual_evidence", "documented_admission_or_statement", "corroborated_external_record", "senior_motive_adjudicator", "panel_motive_adjudication", "motive_unresolved"])
                motive_resolution_rationale = st.text_area("Motive-resolution rationale and independent supporting evidence", height=100)
                final_motive_evidence_reference = st.text_input("Separate final motive-evidence source/reference (required for Lie or Uncertain)", placeholder="Source supporting intent or non-deliberate error")
                resolution_method = st.selectbox("Resolution method", ["consensus_after_independent_review", "senior_adjudicator_decision", "adjudication_panel_decision", "retain_indeterminate_due_to_evidence", "unresolved_refer_for_further_evidence"])
                adjudicator_id = st.text_input("Adjudicator ID / pseudonymous profile", placeholder="ADJ01")
                resolution_rationale = st.text_area("Resolution rationale and basis", height=100)
                resolution_evidence_id = st.text_input("Final evidence record ID", placeholder="EVID-ST001-FINAL")
                resolution_evidence_source = st.text_input("Final evidence source / citation", placeholder="Source supporting the final decision")
                include_binary = st.checkbox("Include in binary Truth/Falsehood model training", value=False, help="Only verified Truth or Falsehood can be selected for this optional binary supporting experiment.")
                include_three_class = st.checkbox("Include in evidence-status three-class RF training (T/F/I)", value=False, help="Separate baseline experiment; not the motive-driven M2RF target.")
                include_m2rf = st.checkbox("Include in motive-driven M2RF training (Truth / Intentional Lie / Uncertain)", value=False, help="Requires a resolved motive label supported by evidence. Unknown motive must remain excluded.")
                save_resolution = st.form_submit_button("Save final adjudication / disagreement resolution", type="primary")
            if save_resolution:
                try:
                    resolve_statement_adjudication(
                        statement_id=selected_review_sid, final_label=final_label,
                        resolution_status=resolution_status, resolution_method=resolution_method,
                        adjudicator_id=adjudicator_id, resolution_rationale=resolution_rationale,
                        evidence_id=resolution_evidence_id, evidence_source=resolution_evidence_source,
                        include_for_binary_training=include_binary,
                        include_for_multiclass_training=include_three_class,
                        final_motive_label=final_motive_label,
                        motive_resolution_method=motive_resolution_method,
                        motive_resolution_rationale=motive_resolution_rationale,
                        motive_evidence_reference=final_motive_evidence_reference,
                        include_for_m2rf_training=include_m2rf,
                    )
                    st.success("Resolution saved. Original independent ratings are retained, the current manifest is updated, and trained models have been invalidated.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        st.divider()
        st.subheader("D. Audit exports")
        if not annotation_history.empty:
            st.download_button("Download full reviewer annotation history (CSV)", annotation_history.to_csv(index=False).encode("utf-8-sig"), "reviewer_annotations_history.csv", "text/csv")
        if not resolution_history.empty:
            st.download_button("Download adjudication / resolution history (CSV)", resolution_history.to_csv(index=False).encode("utf-8-sig"), "adjudication_resolution_history.csv", "text/csv")

# ---------------------------------------------------------------------------
# Research method and safeguards
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("Method, safeguards and limitations")
    st.markdown("""
### Evidence-status labels
- **verified_truth**: independent, sufficiently reliable evidence corroborates the atomic factual claim.
- **verified_falsehood**: independent, sufficiently reliable evidence contradicts the atomic factual claim. Factual falsity does not by itself establish intentional lying.
- **indeterminate**: evidence is insufficient, conflicting or unable to resolve the claim. This is an evidence status, not a behavioural class.

### Main M2RF target: motive-driven classification
- **Truth**: an atomic factual claim is independently verified as true.
- **Intentional Lie**: the claim is independently verified as false, and additional contextual evidence supports deliberate intent to mislead.
- **Uncertain / non-deliberate falsehood**: the claim is independently verified as false, and additional contextual evidence supports a non-deliberate error (for example, a documented memory error or correction). Mere absence of evidence of intent is not enough to label a case non-deliberate.
- **Motive unresolved**: factual status may be false, but intention cannot be established; this is retained for audit and excluded from M2RF training. It is not silently forced into Uncertain.

Facial Action Units, EfficientNet features and LIWC scores are predictors for the adjudicated target. They must never be used as the evidence that a person intended to deceive. Conviction, denial, nervousness or a facial movement alone are not sufficient motive evidence.

### Integrated workflow
1. Register a locally held interview and document source-rights and ethics status.
2. Assign a stable pseudonymous participant ID and segment the interview into timestamped factual statements.
3. Review each segment and confirm whether the visible face can reasonably be associated with the statement speaker.
4. Extract the original 17-AU schema where supported. In the current Py-Feat Detectorv2 path, AU45 may require independent human FACS or validated external coding; it is never replaced by another AU.
5. Export unchanged transcript text files and process them using separately licensed LIWC software.
6. Import the 18 configured LIWC columns. The source Chapter Three names 13 categories; five configured fields are provisional until checked against the original LIWC export/codebook.
7. Obtain independent factual-evidence and motive assessments, calculate each reliability measure separately, and resolve disagreements with written rationale.
8. Mark only resolved, evidence-supported motive labels for M2RF training; exclude unresolved motive cases.
9. Train the primary FACS(17)+LIWC(18) M2RF experiment and compare Random Forest with RBF-SVM, XGBoost, CatBoost and LightGBM.
10. Use an approximately 80:20 participant-grouped held-out split and ten-fold participant-grouped CV inside the training cohort when class-by-participant counts permit it. The application stops rather than reverting to row-wise CV if this cannot be supported.
11. Run exploratory statement-level predictions and export model comparisons and audit records.

### Data and ethics safeguards
- Video processing is blocked unless source-rights status is approved/permitted/licensed/public domain and ethics status is approved/waived. These status values are researcher declarations and are not independently verified by the software.
- Facial extraction is withheld for statement segments not manually reviewed for speaker-face correspondence.
- Frames with zero or multiple detected faces are not assigned to a speaker. Single-face filtering is not a substitute for speaker identification.
- AU records below the configured valid-frame fraction are stored as missing, not zeros.
- LIWC scores must come from a valid licensed LIWC installation. The application does not bundle a proprietary dictionary or calculate LIWC scores.
- Draft and pending statements can remain in the project. Only adjudicated, evidence-referenced records explicitly marked for training enter binary supervised training.
- Indeterminate records remain in the dataset but are excluded from binary truth/falsehood model fitting.
- Keep direct identifiers, consent documents and linkage keys outside the analysis workspace. Secure the computer and backups.

### Current research limitations
- Py-Feat AU values are automated estimates, not expert human FACS coding.
- Local automatic speech transcription uses faster-whisper; diarisation uses the gated pyannote Community-1 model and requires the researcher to accept its model conditions and provide a Hugging Face token.
- Face-to-speaker linking is an experimental AU25/AU26 synchrony ranking between anonymous diarisation labels and ephemeral within-video face tracks. It is not a validated active-speaker identity system; every candidate requires human confirmation and a pilot accuracy study.
- The LIWC stage still requires the researcher to run licensed LIWC software outside this application and import its CSV output.
- The prediction workflow uses a trained model and stored features but does not constitute a validated real-time or forensic decision system.
- The application calculates Cohen's kappa for two reviewers and nominal Krippendorff's alpha for three or more reviewer profiles from the latest independent ratings. Reviewer IDs are not authenticated accounts; independent review must be operationally enforced by the research team.
- The primary M2RF experiment predicts motive-adjudicated research categories: Truth, Intentional Lie and Uncertain/non-deliberate falsehood. A separate evidence-status Random Forest continues to predict Truth, Falsehood and Indeterminate as a different task.
- The M2RF Random Forest uses standard scikit-learn tree construction. The research-specific contribution is the motive ontology, evidence and reviewer/adjudication constraints, multimodal feature pipeline and participant-grouped benchmark protocol; adding a third class alone is not a new Random Forest algorithm.
- The original chapter supplies the 3,720 frame-observation / 89 participant targets. The blank templates do not contain historical research data. Frame rows are retained for provenance and then aggregated to one row per statement for primary modelling; frame count must not be reported as number of independent statements.
- The three-class M2RF benchmark includes RF, RBF-SVM, XGBoost, CatBoost and LightGBM. Ten-fold participant-grouped tuning and the approximate 80:20 participant holdout are conditional on adequate participant representation in every class.
- The original LIWC source discrepancy remains: 13 variables are expressly named in the supplied Chapter Three although the abstract says 18. Five of the configured 18 are provisional pending the original LIWC export/codebook.
- Probability calibration, confidence intervals, cluster-aware statistical comparison, source-aware validation and external validation remain further research requirements.
- A successful software run does not establish that the research labels, evidence, data rights, consent, licence or scientific conclusions are valid.
""")


# ---------------------------------------------------------------------------
# Original M2RF study profile: 89 participants / 3,720 frame observations
# ---------------------------------------------------------------------------
with tabs[9]:
    st.header("Original M2RF study profile and frame-observation import")
    st.warning(
        "The original target of 3,720 frame observations and 89 participants is a study profile, not preloaded data. "
        "The application does not manufacture observations, participant identities, labels or feature values."
    )
    templates = create_study_templates()
    participant_path = METADATA / "participants.csv"
    participant_template_path = ROOT / "data" / "templates" / "participants_89_template.csv"
    frame_template_path = ROOT / "data" / "templates" / "frame_observations_3720_template.csv"
    frame_path = PROCESSED / "frame_observations.csv"
    st.subheader("A. Original study targets")
    k = st.columns(3)
    k[0].metric("Target participants", STUDY_TARGETS["participant_target"])
    k[1].metric("Target frame observations", f"{STUDY_TARGETS['frame_observation_target']:,}")
    k[2].metric("Configured FACS / LIWC", f"{len(CONFIG['au_features'])} / {len(CONFIG['liwc_features'])}")
    st.caption("Legacy class counts reported in the supplied thesis: Truth 1,500; Lie 1,440; Uncertain 780. These are original source labels only—not confirmed counts under the revised motive-aware definitions. Each legacy record must be re-adjudicated before inclusion in M2RF training.")
    st.dataframe(pd.DataFrame([
        {"Original thesis label (legacy)": "Truth", "Reported source count": 1500, "M2RF training use": "Reconfirm factual evidence and adjudicate"},
        {"Original thesis label (legacy)": "Lie", "Reported source count": 1440, "M2RF training use": "Requires independent evidence of deliberate intent"},
        {"Original thesis label (legacy)": "Uncertain", "Reported source count": 780, "M2RF training use": "Requires independent evidence supporting a non-deliberate error"},
    ]), use_container_width=True, hide_index=True)

    st.subheader("B. Pseudonymous participant register")
    participants = pd.read_csv(participant_path, dtype=str, keep_default_na=False) if participant_path.exists() else pd.DataFrame()
    if not participants.empty:
        registered = participants.registration_status.astype(str).str.lower().isin(["registered", "active", "enrolled"]).sum()
        st.metric("Registered participants", f"{registered} / 89")
        st.caption("P001–P089 are placeholder slots until the research team replaces them with its real pseudonymous participant mappings and marks each valid record as registered.")
    st.download_button("Download editable 89-participant register", participant_template_path.read_bytes(), "participants_89_template.csv", "text/csv")
    uploaded_participants = st.file_uploader("Upload completed pseudonymous participant register", type=["csv"], key="m2rf_participant_register")
    if uploaded_participants is not None and st.button("Validate and save participant register", key="save_m2rf_participants"):
        try:
            pdata = pd.read_csv(uploaded_participants, dtype=str, keep_default_na=False)
            result = save_participant_register(pdata)
            st.success(f"Saved {result['registered_participants']} registered pseudonymous participants.")
        except Exception as exc:
            st.error(str(exc))

    st.subheader("C. Import the 3,720 frame-level observations")
    st.write(
        "Each row represents one sampled video-frame observation, not one independent participant or one statement. "
        "Every frame row must link to a participant, pseudonymous speaker, interview, video and parent statement. "
        "The 17 AU measurements are stored at frame level. LIWC remains statement-level and is joined once after AU aggregation."
    )
    st.download_button("Download blank 3,720-observation import template", frame_template_path.read_bytes(), "frame_observations_3720_template.csv", "text/csv")
    uploaded_frames = st.file_uploader("Upload populated frame-observation CSV", type=["csv"], key="m2rf_frame_import")
    if uploaded_frames is not None:
        try:
            frame_preview = pd.read_csv(uploaded_frames, dtype=str, keep_default_na=False)
            strict_counts = st.checkbox("Require exactly 3,720 observations and 89 distinct participants", value=True, key="m2rf_strict_counts")
            frame_report = validate_frame_observations(frame_preview, require_target_counts=strict_counts)
            count_cols = st.columns(3)
            count_cols[0].metric("Frame observations", f"{frame_report['observation_count']:,} / 3,720")
            count_cols[1].metric("Participants", f"{frame_report['participant_count']} / 89")
            count_cols[2].metric("Statements represented", frame_report["statement_count"])
            for issue in frame_report["issues"]:
                st.error(issue)
            for warning in frame_report["warnings"]:
                st.warning(warning)
            st.dataframe(frame_preview.head(20), use_container_width=True)
            if st.button("Validate and import frame observations", type="primary", disabled=bool(frame_report["issues"]), key="save_m2rf_frame_observations"):
                try:
                    saved = save_frame_observations(frame_preview, require_target_counts=strict_counts)
                    st.success(f"Imported {saved['observation_count']:,} frame observations from {saved['participant_count']} participants.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not read the frame-observation CSV: {exc}")

    if frame_path.exists():
        st.subheader("D. Review / code missing AU45 values")
        frame_data = pd.read_csv(frame_path, dtype=str, keep_default_na=False)
        st.download_button(
            "Download current frame observations for AU45 coding",
            frame_path.read_bytes(), "frame_observations_for_AU45_coding.csv", "text/csv",
        )
        st.caption("The current Py-Feat Detectorv2 output may omit AU45 (blink). Complete the AU45 column using an independent human FACS coder or a validated external detector, and enter the method/coder in AU45_coding_source for every populated value. Do not substitute AU17 or another AU.")
        st.subheader("E. Convert frame observations to statement-level modelling features")
        current_report = validate_frame_observations(frame_data, require_target_counts=False)
        a, b, c = st.columns(3)
        a.metric("Imported frame observations", len(frame_data))
        b.metric("Distinct participants", frame_data.participant_id.nunique())
        c.metric("Distinct linked statements", frame_data.statement_id.nunique())
        for warning in current_report["warnings"]:
            st.warning(warning)
        if st.button("Aggregate 17 AU frame values to statement-level medians", type="primary", key="aggregate_m2rf_frames"):
            try:
                aggregated = aggregate_frame_observations(frame_data)
                # Add participant ID to the statement manifest for grouped evaluation.
                from src.project import _write_csv_atomic, STATEMENT_COLUMNS
                manifest = load_statements()
                mapping = frame_data.groupby("statement_id").agg(participant_id=("participant_id", "first"), participant_n=("participant_id", "nunique"), speaker_id=("speaker_id", "first"), speaker_n=("speaker_id", "nunique")).reset_index()
                if (mapping.participant_n != 1).any() or (mapping.speaker_n != 1).any():
                    raise ValueError("A statement is linked to multiple participants or speaker IDs; resolve this before aggregation.")
                if "participant_id" not in manifest.columns:
                    manifest["participant_id"] = ""
                for _, mrow in mapping.iterrows():
                    idx = manifest.index[manifest.statement_id.astype(str) == str(mrow.statement_id)]
                    if len(idx) == 1:
                        if str(manifest.at[idx[0], "speaker_id"]) != str(mrow.speaker_id):
                            raise ValueError(f"Frame and statement speaker IDs disagree for {mrow.statement_id}.")
                        manifest.at[idx[0], "participant_id"] = str(mrow.participant_id)
                _write_csv_atomic(manifest[STATEMENT_COLUMNS], METADATA / "statements.csv")
                merged = upsert_au_features(aggregated.drop(columns=["source_frame_observation_count"]))
                st.success(f"Aggregated {len(frame_data):,} frame observations into {len(aggregated)} statement-level AU feature records. Import the 18 configured LIWC variables, then merge and validate the 35-feature FACS+LIWC matrix.")
                st.dataframe(aggregated.head(20), use_container_width=True)
            except Exception as exc:
                st.error(f"Frame-to-statement aggregation failed: {exc}")
    else:
        st.info("No frame-observation dataset has been imported yet. The 3,720-row template is blank apart from observation IDs.")

    st.subheader("F. Feature schema reconciliation")
    st.write("The application now configures exactly 17 FACS AU columns and 18 LIWC study columns for the original bimodal M2RF experiment.")
    st.dataframe(pd.DataFrame({"FACS AU feature": pd.Series(CONFIG["au_features"]), "LIWC study feature": pd.Series(CONFIG["liwc_features"])}), use_container_width=True)
    st.warning(
        "The supplied Chapter Three explicitly names 13 LIWC categories while the abstract reports 18. Five additional fields "
        "(insight, cause, discrepancy, family and friends) are provisional candidates in this 18-column schema. Confirm these "
        "against the original LIWC-22 output/codebook before describing this as an exact reproduction of the historic 18 variables."
    )
