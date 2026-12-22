import pandas as pd
import numpy as np
import pytest

import src.project as project
from src.schema import load_config


def configure_tmp_project(monkeypatch, tmp_path):
    monkeypatch.setattr(project, "ROOT", tmp_path)
    monkeypatch.setattr(project, "DATA", tmp_path / "data")
    monkeypatch.setattr(project, "METADATA", tmp_path / "data" / "metadata")
    monkeypatch.setattr(project, "RAW_VIDEOS", tmp_path / "data" / "raw_videos")
    monkeypatch.setattr(project, "PROCESSED", tmp_path / "data" / "processed")
    monkeypatch.setattr(project, "TEMPLATES", tmp_path / "data" / "templates")
    project.TEMPLATES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=project.VIDEO_COLUMNS).to_csv(project.TEMPLATES / "videos.csv", index=False)
    pd.DataFrame(columns=project.STATEMENT_COLUMNS).to_csv(project.TEMPLATES / "statements.csv", index=False)
    project.ensure_project_structure()


def registered_interview():
    return project.register_interview_video(
        interview_id="INT001", video_id="VID001", cohort="consented",
        source_type="consented_interview", source_url="", retrieval_date="2026-12-18",
        rights_status="approved", ethics_status="approved",
        original_filename="interview.mp4", content=b"test-video-bytes",
    )


def statement_frame(face_reviewed=False):
    return pd.DataFrame([{
        "statement_id": "ST001", "speaker_id": "SP001",
        "statement_start_seconds": 1.0, "statement_end_seconds": 4.0,
        "transcript": "This is a statement with its stop words.", "language": "English",
        "label": "indeterminate", "annotation_status": "pending", "evidence_id": "",
        "include_for_training": False, "face_speaker_reviewed": face_reviewed,
        "face_speaker_review_notes": "Reviewed in the source video" if face_reviewed else "",
    }])


def test_register_and_save_interview_segments(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    video = registered_interview()
    saved = project.save_interview_statements("INT001", video, statement_frame())
    assert len(saved) == 1
    assert saved.iloc[0].interview_id == "INT001"
    assert saved.iloc[0].video_id == "VID001"
    assert (tmp_path / video["local_video_path"]).exists()
    loaded = project.statements_for_interview("INT001")
    assert loaded.iloc[0].annotation_status == "pending"


def test_au_extraction_skips_segments_without_manual_speaker_face_review(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    video = registered_interview()
    project.save_interview_statements("INT001", video, statement_frame(face_reviewed=False))

    def fake_extract(*args, **kwargs):
        raise AssertionError("Extractor must not run before manual face/speaker review")

    monkeypatch.setattr(project, "extract_statement_aus", fake_extract)
    au, audit = project.extract_interview_aus("INT001")
    assert audit.iloc[0].au_extraction_status == "awaiting_manual_face_speaker_review"
    assert au.iloc[0]["AU01"] != au.iloc[0]["AU01"]  # NaN, not a fabricated zero


def test_au_extraction_runs_after_manual_review_and_quality_gate(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    video = registered_interview()
    project.save_interview_statements("INT001", video, statement_frame(face_reviewed=True))
    cfg = load_config()

    def fake_extract(*args, **kwargs):
        return {
            "valid_frame_count": 3, "sampled_frame_count": 4,
            "decoded_frame_count": 4, "multiple_face_frame_count": 0,
            "valid_frame_fraction": 0.75,
            **{name: 0.25 for name in cfg["au_features"]},
        }

    monkeypatch.setattr(project, "extract_statement_aus", fake_extract)
    au, audit = project.extract_interview_aus("INT001")
    assert audit.iloc[0].au_extraction_status == "complete"
    assert au.iloc[0]["AU01"] == 0.25
    assert bool(audit.iloc[0].manual_speaker_face_reviewed)


def test_feature_sources_outer_merge_without_zero_filling(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    cfg = load_config()
    au = pd.DataFrame([{"statement_id": "ST001", "speaker_id": "SP001", **{c: 0.3 for c in cfg["au_features"]}}])
    project.upsert_au_features(au)
    merged = pd.read_csv(project.PROCESSED / "features.csv")
    assert merged.loc[0, "AU01"] == 0.3
    assert pd.isna(merged.loc[0, "negemo"])

    liwc = pd.DataFrame([{"statement_id": "ST001", "speaker_id": "SP001", **{c: 2.5 for c in cfg["liwc_features"]}}])
    merged = project.upsert_liwc_features(liwc)
    assert merged.loc[0, "AU01"] == 0.3
    assert merged.loc[0, "negemo"] == 2.5


def test_extraction_is_blocked_without_ethics_or_rights_clearance(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    video = registered_interview()
    videos = project.load_videos()
    videos.loc[0, "ethics_status"] = "pending"
    videos.to_csv(project.METADATA / "videos.csv", index=False)
    project.save_interview_statements("INT001", video, statement_frame(face_reviewed=True))
    with pytest.raises(project.ProjectWorkflowError, match="Ethics status"):
        project.extract_interview_aus("INT001")


def test_training_ignores_pending_draft_rows_but_keeps_grouped_speakers(monkeypatch, tmp_path):
    import json
    from sklearn.linear_model import LogisticRegression
    import src.modeling as modeling

    cfg = load_config()
    statements = []
    features = []
    for label, prefix, target in [("verified_truth", "T", 1), ("verified_falsehood", "F", 0)]:
        for index in range(4):
            sid = f"{prefix}{index:02d}"
            speaker = f"P{prefix}{index:02d}"
            statements.append({
                "statement_id": sid, "speaker_id": speaker, "interview_id": f"I{prefix}{index:02d}",
                "cohort": "pilot", "statement_start_seconds": 1, "statement_end_seconds": 2,
                "transcript": "A synthetic test statement", "language": "English", "label": label,
                "annotation_status": "adjudicated", "evidence_id": f"E{sid}", "include_for_training": True,
            })
            feature_row = {"statement_id": sid, "speaker_id": speaker}
            for name in cfg["au_features"] + cfg["liwc_features"]:
                feature_row[name] = float(target) + (index * 0.01)
            features.append(feature_row)
    # Pending data is present in the workspace but must not be used for training.
    statements.append({
        "statement_id": "DRAFT01", "speaker_id": "PDRAFT", "interview_id": "IDRAFT",
        "cohort": "pilot", "statement_start_seconds": 1, "statement_end_seconds": 2,
        "transcript": "Pending synthetic draft", "language": "English", "label": "indeterminate",
        "annotation_status": "pending", "evidence_id": "", "include_for_training": False,
    })
    draft_feature = {"statement_id": "DRAFT01", "speaker_id": "PDRAFT"}
    draft_feature.update({name: 0.5 for name in cfg["au_features"] + cfg["liwc_features"]})
    features.append(draft_feature)

    statements_path = tmp_path / "statements.csv"
    features_path = tmp_path / "features.csv"
    pd.DataFrame(statements).to_csv(statements_path, index=False)
    pd.DataFrame(features).to_csv(features_path, index=False)
    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(modeling, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(modeling, "_make_estimators", lambda seed: [
        ("test_logistic", LogisticRegression(max_iter=2000), {"model__C": [1.0]})
    ])
    result = modeling.train_all(statements_path, features_path, min_speakers_per_class=3)
    assert result["train_statements"] + result["test_statements"] == 8
    assert "PDRAFT" not in result["train_speakers"]
    assert "PDRAFT" not in result["test_speakers"]
    assert not set(result["train_speakers"]) & set(result["test_speakers"])


def test_changing_speaker_invalidates_previous_feature_rows(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    video = registered_interview()
    project.save_interview_statements("INT001", video, statement_frame(face_reviewed=True))
    cfg = load_config()
    au = pd.DataFrame([{"statement_id": "ST001", "speaker_id": "SP001", **{c: 0.2 for c in cfg["au_features"]}}])
    project.upsert_au_features(au)

    changed = statement_frame(face_reviewed=True)
    changed.loc[0, "speaker_id"] = "SP009"
    project.save_interview_statements("INT001", video, changed)

    features_path = project.PROCESSED / "features.csv"
    assert features_path.exists()
    features = pd.read_csv(features_path)
    assert features.empty


def test_transcript_revision_invalidates_liwc_but_preserves_au(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    video = registered_interview()
    project.save_interview_statements("INT001", video, statement_frame(face_reviewed=True))
    cfg = load_config()
    au = pd.DataFrame([{"statement_id": "ST001", "speaker_id": "SP001", **{c: 0.2 for c in cfg["au_features"]}}])
    liwc = pd.DataFrame([{"statement_id": "ST001", "speaker_id": "SP001", **{c: 1.2 for c in cfg["liwc_features"]}}])
    project.upsert_au_features(au)
    project.upsert_liwc_features(liwc)

    edited = statement_frame(face_reviewed=True)
    edited.loc[0, "transcript"] = "The transcript has been revised."
    project.save_interview_statements("INT001", video, edited)

    au_rows = pd.read_csv(project.PROCESSED / "au_features.csv")
    liwc_rows = pd.read_csv(project.PROCESSED / "liwc_features.csv")
    assert len(au_rows) == 1
    assert len(liwc_rows) == 0
