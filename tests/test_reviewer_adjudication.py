import pandas as pd
import pytest

import src.project as project
from src.reliability import calculate_reliability, latest_ratings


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


def add_statement():
    return pd.DataFrame([{
        "statement_id": "ST001", "speaker_id": "SP001",
        "statement_start_seconds": 1.0, "statement_end_seconds": 3.0,
        "transcript": "The meeting occurred on Monday.", "language": "English",
        "label": "indeterminate", "annotation_status": "pending", "evidence_id": "",
        "include_for_training": False, "face_speaker_reviewed": False,
        "face_speaker_review_notes": "",
    }])


def test_latest_ratings_keeps_latest_per_reviewer_and_statement():
    annotations = pd.DataFrame([
        {"statement_id": "S1", "reviewer_id": "R1", "label": "verified_truth", "annotation_timestamp_utc": "2026-01-01T00:00:00Z"},
        {"statement_id": "S1", "reviewer_id": "R1", "label": "indeterminate", "annotation_timestamp_utc": "2026-01-02T00:00:00Z"},
        {"statement_id": "S1", "reviewer_id": "R2", "label": "indeterminate", "annotation_timestamp_utc": "2026-01-01T00:00:00Z"},
    ])
    latest = latest_ratings(annotations)
    assert len(latest) == 2
    assert set(latest.label) == {"indeterminate"}


def test_cohen_kappa_used_for_two_reviewers():
    rows = []
    left = ["verified_truth", "verified_truth", "verified_falsehood", "indeterminate"]
    right = ["verified_truth", "verified_falsehood", "verified_falsehood", "indeterminate"]
    for i, (a, b) in enumerate(zip(left, right)):
        rows += [
            {"statement_id": f"S{i}", "reviewer_id": "R1", "label": a, "annotation_timestamp_utc": f"2026-01-01T00:00:0{i}Z"},
            {"statement_id": f"S{i}", "reviewer_id": "R2", "label": b, "annotation_timestamp_utc": f"2026-01-01T00:00:0{i}Z"},
        ]
    result = calculate_reliability(pd.DataFrame(rows))
    assert result["measure"] == "Cohen's kappa"
    assert result["complete_statement_count"] == 4
    assert result["coefficient"] is not None


def test_krippendorff_alpha_used_for_three_or_more_reviewers():
    rows = []
    ratings = {
        "R1": ["verified_truth", "verified_falsehood", "indeterminate"],
        "R2": ["verified_truth", "verified_falsehood", "indeterminate"],
        "R3": ["verified_truth", "indeterminate", "indeterminate"],
    }
    for reviewer, labels in ratings.items():
        for i, label in enumerate(labels):
            rows.append({
                "statement_id": f"S{i}", "reviewer_id": reviewer,
                "label": label, "annotation_timestamp_utc": f"2026-01-01T00:00:0{i}Z",
            })
    result = calculate_reliability(pd.DataFrame(rows))
    assert result["measure"] == "Krippendorff's alpha (nominal)"
    assert result["coefficient"] is not None
    assert result["reviewer_count"] == 3


def test_reviewer_ratings_are_append_only_and_resolution_requires_two_reviewers(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    project._write_csv_atomic(add_statement().reindex(columns=project.STATEMENT_COLUMNS).fillna(""), project.METADATA / "statements.csv")
    kwargs = dict(evidence_id="E1", evidence_source="Official record", evidence_justification="Record supports this status.")
    project.save_reviewer_annotation(statement_id="ST001", reviewer_id="R1", label="verified_truth", **kwargs)
    with pytest.raises(project.ProjectWorkflowError, match="At least two distinct"):
        project.resolve_statement_adjudication(
            statement_id="ST001", final_label="verified_truth", resolution_status="resolved",
            resolution_method="consensus_after_independent_review", adjudicator_id="A1",
            resolution_rationale="Decision rationale", evidence_id="EF", evidence_source="Final source",
        )
    project.save_reviewer_annotation(statement_id="ST001", reviewer_id="R2", label="indeterminate", **kwargs)
    assert len(project.load_reviewer_annotations()) == 2
    resolved = project.resolve_statement_adjudication(
        statement_id="ST001", final_label="indeterminate", resolution_status="resolved",
        resolution_method="senior_adjudicator_decision", adjudicator_id="A1",
        resolution_rationale="The record does not establish the date conclusively.",
        evidence_id="EF", evidence_source="Official archive", include_for_binary_training=False,
        include_for_multiclass_training=True,
    )
    saved = project.load_statements().iloc[0]
    assert resolved["reviewer_count"] == "2"
    assert saved.label == "indeterminate"
    assert saved.annotation_status == "adjudicated"
    assert str(saved.include_for_training).lower() == "false"
    assert str(saved.include_for_multiclass_training).lower() == "true"
    assert saved.final_adjudication_status == "resolved"
    assert len(project.load_adjudication_resolutions()) == 1


def test_unresolved_case_cannot_enter_training(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    project._write_csv_atomic(add_statement().reindex(columns=project.STATEMENT_COLUMNS).fillna(""), project.METADATA / "statements.csv")
    for reviewer in ["R1", "R2"]:
        project.save_reviewer_annotation(
            statement_id="ST001", reviewer_id=reviewer, label="indeterminate",
            evidence_id=f"E-{reviewer}", evidence_source="Archive",
            evidence_justification="Insufficient evidence.",
        )
    with pytest.raises(project.ProjectWorkflowError, match="Unresolved statements"):
        project.resolve_statement_adjudication(
            statement_id="ST001", final_label="indeterminate", resolution_status="unresolved",
            resolution_method="unresolved_refer_for_further_evidence", adjudicator_id="A1",
            resolution_rationale="More information is needed.", evidence_id="EF", evidence_source="Archive",
            include_for_multiclass_training=True,
        )


def test_m2rf_motive_labels_require_reviewer_justification_and_two_motive_ratings(monkeypatch, tmp_path):
    configure_tmp_project(monkeypatch, tmp_path)
    statement = add_statement()
    statement.loc[:, "label"] = "verified_falsehood"
    project._write_csv_atomic(statement.reindex(columns=project.STATEMENT_COLUMNS).fillna(""), project.METADATA / "statements.csv")
    common = dict(evidence_id="E1", evidence_source="Independent documentary record", evidence_justification="The record contradicts the factual claim.")
    with pytest.raises(project.ProjectWorkflowError, match="motive justification"):
        project.save_reviewer_annotation(
            statement_id="ST001", reviewer_id="R1", label="verified_falsehood",
            motive_label="intentional_lie", motive_justification="", **common,
        )
    project.save_reviewer_annotation(
        statement_id="ST001", reviewer_id="R1", label="verified_falsehood",
        motive_label="intentional_lie", motive_justification="Independent evidence supports deliberate misrepresentation.",
        motive_evidence_reference="Corroborated contemporaneous message MSG-44", **common,
    )
    project.save_reviewer_annotation(
        statement_id="ST001", reviewer_id="R2", label="verified_falsehood",
        motive_label="motive_unresolved", motive_justification="", **common,
    )
    with pytest.raises(project.ProjectWorkflowError, match="at least two distinct reviewers to provide a resolved motive assessment"):
        project.resolve_statement_adjudication(
            statement_id="ST001", final_label="verified_falsehood", resolution_status="resolved",
            resolution_method="senior_adjudicator_decision", adjudicator_id="ADJ01",
            resolution_rationale="Factual falsity is supported.", evidence_id="EF", evidence_source="Record",
            final_motive_label="intentional_lie", motive_resolution_method="senior_motive_adjudicator",
            motive_resolution_rationale="Independent contextual evidence supports intent.",
            motive_evidence_reference="Corroborated contemporaneous message MSG-44", include_for_m2rf_training=True,
        )
    project.save_reviewer_annotation(
        statement_id="ST001", reviewer_id="R2", label="verified_falsehood",
        motive_label="intentional_lie",
        motive_justification="A contemporaneous message supports deliberate misrepresentation.",
        motive_evidence_reference="Corroborated contemporaneous message MSG-44", **common,
    )
    base_resolution = dict(
        statement_id="ST001", final_label="verified_falsehood", resolution_status="resolved",
        resolution_method="senior_adjudicator_decision", adjudicator_id="ADJ01",
        resolution_rationale="Factual falsity is supported.", evidence_id="EF", evidence_source="Record",
        final_motive_label="intentional_lie", motive_resolution_method="senior_motive_adjudicator",
        motive_resolution_rationale="Independent contextual evidence supports intent.", include_for_m2rf_training=True,
    )
    with pytest.raises(project.ProjectWorkflowError, match="separate final motive-evidence source/reference"):
        project.resolve_statement_adjudication(**base_resolution)
    result = project.resolve_statement_adjudication(
        **base_resolution, motive_evidence_reference="Corroborated contemporaneous message MSG-44"
    )
    assert result["final_motive_evidence_reference"] == "Corroborated contemporaneous message MSG-44"
