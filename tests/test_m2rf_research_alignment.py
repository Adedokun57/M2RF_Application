from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from src.deception_extender import MotiveDrivenRandomForestClassifier

from src.schema import load_config, motive_training_rows
from src.reliability import calculate_reliability
from src.study_profile import (
    STUDY_TARGETS, create_study_templates, frame_observation_columns,
    aggregate_frame_observations, save_frame_observations,
)
import src.modeling as modeling


def test_original_study_templates_are_placeholders_with_requested_counts(tmp_path):
    paths = create_study_templates(tmp_path)
    participants = pd.read_csv(paths["participants_template"], dtype=str, keep_default_na=False)
    frames = pd.read_csv(paths["frame_template"], dtype=str, keep_default_na=False)
    assert len(participants) == 89
    assert len(frames) == 3720
    assert participants.registration_status.eq("unassigned_slot").all()
    assert frames["AU01"].eq("").all()
    assert STUDY_TARGETS["participant_target"] == 89
    assert STUDY_TARGETS["frame_observation_target"] == 3720


def test_frame_aggregation_uses_statement_level_medians():
    cfg = load_config()
    rows = []
    for frame_index, value in enumerate([0.2, 0.4, 0.8]):
        row = {
            "observation_id": f"O{frame_index}", "participant_id": "P001",
            "speaker_id": "SPK001", "interview_id": "INT001", "video_id": "VID001",
            "statement_id": "ST001", "frame_index": frame_index,
            "timestamp_seconds": frame_index * 0.05,
            "AU45_coding_source": "Human FACS coder REV01",
        }
        row.update({feature: value for feature in cfg["au_features"]})
        rows.append(row)
    aggregated = aggregate_frame_observations(pd.DataFrame(rows))
    assert len(aggregated) == 1
    assert aggregated.loc[0, "AU01"] == pytest.approx(0.4)
    assert aggregated.loc[0, "source_frame_observation_count"] == 3


def test_frame_import_checks_statement_mapping_before_writing(tmp_path):
    metadata = tmp_path / "data" / "metadata"
    metadata.mkdir(parents=True)
    pd.DataFrame([{"statement_id": "ST001", "speaker_id": "SPK_WRONG", "participant_id": ""}]).to_csv(
        metadata / "statements.csv", index=False
    )
    cfg = load_config()
    row = {
        "observation_id": "O1", "participant_id": "P001", "speaker_id": "SPK001",
        "interview_id": "INT001", "video_id": "VID001", "statement_id": "ST001",
        "frame_index": 1, "timestamp_seconds": 0.05, "AU45_coding_source": "Human FACS coder REV01",
    }
    row.update({feature: 0.5 for feature in cfg["au_features"]})
    with pytest.raises(ValueError, match="mapping mismatch"):
        save_frame_observations(pd.DataFrame([row]), tmp_path, require_target_counts=False)
    assert not (tmp_path / "data" / "processed" / "frame_observations.csv").exists()



def test_frame_import_requires_provenance_for_populated_au45():
    cfg = load_config()
    row = {
        "observation_id": "OBS1", "participant_id": "P001", "speaker_id": "SPK001",
        "interview_id": "INT001", "video_id": "VID001", "statement_id": "ST001",
        "frame_index": 1, "timestamp_seconds": 0.05, "AU45_coding_source": "",
    }
    row.update({feature: 0.2 for feature in cfg["au_features"]})
    report = __import__("src.study_profile", fromlist=["validate_frame_observations"]).validate_frame_observations(
        pd.DataFrame([row]), require_target_counts=False,
    )
    assert not report["valid"]
    assert any("AU45_coding_source" in issue for issue in report["issues"])

def test_motive_reliability_uses_motive_label_ontology():
    ratings = []
    values = {
        "R1": ["truth", "intentional_lie", "uncertain_unintentional_falsehood", "truth"],
        "R2": ["truth", "intentional_lie", "uncertain_unintentional_falsehood", "intentional_lie"],
    }
    for reviewer, labels in values.items():
        for i, label in enumerate(labels):
            ratings.append({
                "statement_id": f"ST{i}", "reviewer_id": reviewer, "label": label,
                "annotation_timestamp_utc": f"2026-12-01T00:00:0{i}Z",
            })
    result = calculate_reliability(
        pd.DataFrame(ratings),
        valid_labels=["truth", "intentional_lie", "uncertain_unintentional_falsehood"],
    )
    assert result["reviewer_count"] == 2
    assert result["statement_count"] == 4
    assert result["measure"] == "Cohen's kappa"
    assert result["coefficient"] is not None


def test_motive_training_filter_excludes_unknown_motive_and_unresolved():
    rows = []
    for label, fact, include, status in [
        ("truth", "verified_truth", "true", "resolved"),
        ("intentional_lie", "verified_falsehood", "true", "resolved"),
        ("motive_unresolved", "verified_falsehood", "true", "unresolved"),
        ("uncertain_unintentional_falsehood", "verified_falsehood", "false", "resolved"),
    ]:
        rows.append({
            "include_for_m2rf_training": include, "motive_label": label,
            "motive_adjudication_status": status, "motive_reviewer_count": "2",
            "motive_adjudicator_id": "ADJ01", "motive_resolution_rationale": "Independent source reviewed.",
            "motive_evidence_reference": "Separate contextual record REF-01" if label in {"intentional_lie", "uncertain_unintentional_falsehood"} else "",
            "motive_resolved_at_utc": "2026-12-01T00:00:00Z", "label": fact,
            "annotation_status": "adjudicated",
        })
    selected = motive_training_rows(pd.DataFrame(rows))
    assert selected.motive_label.tolist() == ["truth", "intentional_lie"]


def test_m2rf_training_runs_grouped_80_20_and_ten_fold_cv(monkeypatch, tmp_path):
    cfg = load_config()
    statements = []
    feature_rows = []
    class_names = ["truth", "intentional_lie", "uncertain_unintentional_falsehood"]
    for i in range(90):
        motive = class_names[i % 3]
        fact = "verified_truth" if motive == "truth" else "verified_falsehood"
        sid = f"ST{i:03d}"
        pid = f"P{i:03d}"
        statements.append({
            "statement_id": sid, "speaker_id": f"SPK{i:03d}", "participant_id": pid,
            "interview_id": f"INT{i:03d}", "cohort": "pilot",
            "statement_start_seconds": "1", "statement_end_seconds": "2",
            "transcript": "A synthetic statement for pipeline testing.", "language": "English",
            "label": fact, "annotation_status": "adjudicated", "evidence_id": f"E{i:03d}",
            "include_for_training": "false", "include_for_m2rf_training": "true",
            "motive_label": motive, "motive_adjudication_status": "resolved",
            "motive_reviewer_count": "2", "motive_adjudicator_id": "ADJ01",
            "motive_resolution_rationale": "Synthetic test rationale only.",
            "motive_evidence_reference": f"Synthetic motive evidence reference M{i}" if motive != "truth" else "",
            "motive_resolved_at_utc": "2026-12-01T00:00:00Z",
        })
        row = {"statement_id": sid, "speaker_id": f"SPK{i:03d}"}
        for j, feature in enumerate(cfg["au_features"] + cfg["liwc_features"]):
            row[feature] = float((i % 13) / 13 + j / 1000)
        feature_rows.append(row)

    statements_path = tmp_path / "statements.csv"
    features_path = tmp_path / "features.csv"
    pd.DataFrame(statements).to_csv(statements_path, index=False)
    pd.DataFrame(feature_rows).to_csv(features_path, index=False)

    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(modeling, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(
        modeling, "_m2rf_benchmark_estimators",
        lambda seed: ({
            "random_forest": (
                MotiveDrivenRandomForestClassifier(n_estimators=8, random_state=seed, n_jobs=1),
                {"model__max_depth": [None]}, False,
            )
        }, {"xgboost": "not installed", "catboost": "not installed", "lightgbm": "not installed"}),
    )

    result = modeling.train_m2rf_motive_benchmark(statements_path, features_path, min_groups_per_class=5)
    assert result["status"] == "completed_with_benchmark_results"
    assert result["inner_cv_fold_count"] == 10
    assert result["feature_count"] == 35
    assert not set(result["train_participants"]) & set(result["test_participants"])
    assert result["algorithms"]["random_forest"]["status"] == "trained"
    assert result["algorithms"]["random_forest"]["metrics"]["confusion_matrix_class_order"] == [
        "Predicted Truth", "Predicted Lie", "Predicted Uncertain"
    ]


def test_m2rf_requires_stable_participant_id_and_never_falls_back_to_speaker(tmp_path):
    cfg = load_config()
    rows = []
    features = []
    for i, label in enumerate(["truth", "intentional_lie", "uncertain_unintentional_falsehood"] * 5):
        fact = "verified_truth" if label == "truth" else "verified_falsehood"
        sid = f"S{i}"
        rows.append({
            "statement_id": sid, "speaker_id": f"SPK{i}", "participant_id": "",
            "interview_id": "INT", "cohort": "pilot", "statement_start_seconds": 1,
            "statement_end_seconds": 2, "transcript": "Text", "language": "English",
            "label": fact, "annotation_status": "adjudicated", "evidence_id": f"E{i}",
            "include_for_training": "false", "include_for_m2rf_training": "true",
            "motive_label": label, "motive_adjudication_status": "resolved", "motive_reviewer_count": 2,
            "motive_adjudicator_id": "ADJ", "motive_resolution_rationale": "Evidence rationale",
            "motive_evidence_reference": f"Evidence ref {i}" if label != "truth" else "",
            "motive_resolved_at_utc": "2026-12-01T00:00:00Z",
        })
        feature = {"statement_id": sid, "speaker_id": f"SPK{i}"}
        feature.update({name: 0.1 for name in cfg["au_features"] + cfg["liwc_features"]})
        features.append(feature)
    statements_path = tmp_path / "statements.csv"
    features_path = tmp_path / "features.csv"
    pd.DataFrame(rows).to_csv(statements_path, index=False)
    pd.DataFrame(features).to_csv(features_path, index=False)
    result = modeling.train_m2rf_motive_benchmark(statements_path, features_path)
    assert result["status"] == "not_trained"
    assert "stable participant_id" in result["reason"]


def test_configured_liwc_schema_has_18_columns_but_marks_unverified_five():
    cfg = load_config()
    assert len(cfg["liwc_features"]) == 18
    assert cfg["liwc_features"][:13] == [
        "first_person_pronoun", "third_person_pronoun", "negate", "posemo",
        "negemo", "anx", "anger", "sad", "cogproc", "tentat", "certain",
        "social", "differ",
    ]
    notes = str(cfg.get("notes", "")).lower()
    assert "provisional" in notes or "verify" in notes or "chapter three" in notes


def test_deception_extender_rejects_non_three_class_fit_and_maps_predictions():
    model = MotiveDrivenRandomForestClassifier(n_estimators=6, random_state=7, n_jobs=1)
    X = np.array([[0.0], [0.1], [1.0], [1.1], [2.0], [2.1]])
    y = np.array([0, 0, 1, 1, 2, 2])
    model.fit(X, y)
    assert set(model.predict_display_labels(X)) == {
        "Predicted Truth", "Predicted Lie", "Predicted Uncertain"
    }
    with pytest.raises(ValueError, match="requires all three encoded target classes"):
        MotiveDrivenRandomForestClassifier(n_estimators=3, random_state=7).fit(X[:4], y[:4])
