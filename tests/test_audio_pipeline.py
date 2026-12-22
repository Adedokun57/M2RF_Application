import pandas as pd

from src.audio_pipeline import (
    assign_word_speakers, canonical_speaker_map,
    words_to_speech_turns, require_audio_visual_clearance,
    AudioWorkflowError, import_speech_turns_as_draft_statements,
)
from src.pilot_validation import word_error_rate, approximate_diarization_error_rate


def test_word_speaker_assignment_uses_overlap_and_marks_ambiguous():
    diar = pd.DataFrame([
        {"start_seconds": 0.0, "end_seconds": 1.0, "speaker_label": "SPEAKER_0"},
        {"start_seconds": 1.0, "end_seconds": 2.0, "speaker_label": "SPEAKER_1"},
    ])
    mapping = canonical_speaker_map(diar, "INT01")
    words = pd.DataFrame([
        {"start_seconds": 0.2, "end_seconds": 0.6, "word": "hello"},
        {"start_seconds": 0.8, "end_seconds": 1.2, "word": "there"},
    ])
    got = assign_word_speakers(words, diar, mapping)
    assert got.iloc[0].speaker_id == mapping["SPEAKER_0"]
    assert got.iloc[0].speaker_label == "SPEAKER_0"
    assert got.iloc[1].speaker_id == "AMBIGUOUS"
    assert got.iloc[1].speaker_assignment_status == "overlapping_speaker_turns"


def test_speech_turn_grouping_preserves_turn_timestamps_and_speaker_ids():
    words = pd.DataFrame([
        {"start_seconds": 0.0, "end_seconds": 0.2, "word": "Hello", "speaker_id": "SPK_A", "speaker_assignment_status": "assigned"},
        {"start_seconds": 0.25, "end_seconds": 0.5, "word": "there.", "speaker_id": "SPK_A", "speaker_assignment_status": "assigned"},
        {"start_seconds": 0.8, "end_seconds": 1.0, "word": "Yes.", "speaker_id": "SPK_B", "speaker_assignment_status": "assigned"},
    ])
    got = words_to_speech_turns(words, "INT01")
    assert len(got) == 2
    assert got.iloc[0].transcript == "Hello there."
    assert got.iloc[0].speaker_id == "SPK_A"
    assert got.iloc[1].speaker_id == "SPK_B"


def test_audio_processing_clearance_requires_consent_scope():
    record = {"rights_status": "approved", "ethics_status": "approved", "audio_visual_processing_authorized": "false"}
    try:
        require_audio_visual_clearance(record)
    except AudioWorkflowError as exc:
        assert "not authorised" in str(exc)
    else:
        raise AssertionError("Clearance should be blocked without audio/visual authorisation")


def test_import_asr_turns_creates_indeterminate_pending_drafts(monkeypatch, tmp_path):
    import src.project as project
    monkeypatch.setattr(project, "ROOT", tmp_path)
    monkeypatch.setattr(project, "DATA", tmp_path / "data")
    monkeypatch.setattr(project, "METADATA", tmp_path / "data" / "metadata")
    monkeypatch.setattr(project, "RAW_VIDEOS", tmp_path / "data" / "raw_videos")
    monkeypatch.setattr(project, "PROCESSED", tmp_path / "data" / "processed")
    monkeypatch.setattr(project, "TEMPLATES", tmp_path / "data" / "templates")
    project.TEMPLATES.mkdir(parents=True)
    pd.DataFrame(columns=project.VIDEO_COLUMNS).to_csv(project.TEMPLATES / "videos.csv", index=False)
    pd.DataFrame(columns=project.STATEMENT_COLUMNS).to_csv(project.TEMPLATES / "statements.csv", index=False)
    project.ensure_project_structure()
    video = project.register_interview_video(
        interview_id="INT01", video_id="VID01", cohort="pilot", source_type="consented_interview",
        source_url="", retrieval_date="", rights_status="approved", ethics_status="approved",
        original_filename="clip.mp4", content=b"placeholder video bytes",
    )
    turns = pd.DataFrame([{
        "turn_id": "TURN_0001", "speaker_id": "SPK_INT01_01", "start_seconds": 1.0,
        "end_seconds": 2.0, "transcript": "I was at the office.",
    }])
    saved = import_speech_turns_as_draft_statements("INT01", video, turns, project.statements_for_interview("INT01"))
    assert len(saved) == 1
    assert saved.iloc[0].label == "indeterminate"
    assert saved.iloc[0].annotation_status == "pending"
    assert saved.iloc[0].include_for_training in [False, "False"]


def test_wer_and_approximate_der():
    assert word_error_rate("this is a test", "this is test") == 0.25
    reference = pd.DataFrame([{"start_seconds": 0.5, "end_seconds": 1.5, "speaker_id": "R1"}])
    hypothesis = pd.DataFrame([{"start_seconds": 0.5, "end_seconds": 1.5, "speaker_id": "H1"}])
    result = approximate_diarization_error_rate(reference, hypothesis, duration_seconds=2.0, step=0.1, collar=0.0)
    assert result["approximate_DER"] == 0.0


def test_audio_excerpt_timestamps_are_shifted_to_original_video_time():
    from scripts.audio_worker import shift_timestamps_to_video_timeline
    words = pd.DataFrame([{"start_seconds": 0.3, "end_seconds": 0.6}])
    turns = pd.DataFrame([{"start_seconds": 1.0, "end_seconds": 2.0}])
    shift_timestamps_to_video_timeline(words, turns, offset_seconds=45.0)
    assert words.iloc[0].start_seconds == 45.3
    assert words.iloc[0].end_seconds == 45.6
    assert turns.iloc[0].start_seconds == 46.0



def test_approximate_der_is_clipped_to_processed_audio_excerpt():
    reference = pd.DataFrame([
        {"start_seconds": 0.5, "end_seconds": 1.5, "speaker_id": "R1"},
        {"start_seconds": 5.5, "end_seconds": 6.5, "speaker_id": "R1"},
    ])
    hypothesis = pd.DataFrame([
        {"start_seconds": 5.5, "end_seconds": 6.5, "speaker_id": "H1"},
    ])
    result = approximate_diarization_error_rate(
        reference, hypothesis, duration_seconds=10.0, step=0.1, collar=0.0,
        start_seconds=5.0, end_seconds=7.0,
    )
    assert result["approximate_DER"] == 0.0
    assert result["evaluation_start_seconds"] == 5.0
    assert result["evaluation_end_seconds"] == 7.0
