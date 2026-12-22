import json
import pandas as pd
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForest

import src.modeling as modeling


def test_three_class_random_forest_trains_and_predicts_all_required_classes(monkeypatch, tmp_path):
    statements = []
    features = []
    centers = {
        "verified_truth": 0.0,
        "verified_falsehood": 5.0,
        "indeterminate": 10.0,
    }
    for label, center in centers.items():
        for idx in range(4):
            sid = f"{label}_{idx}"
            speaker = f"speaker_{label}_{idx}"
            statements.append({
                "statement_id": sid, "speaker_id": speaker, "interview_id": f"I_{sid}",
                "cohort": "pilot", "statement_start_seconds": 1.0, "statement_end_seconds": 2.0,
                "transcript": "Synthetic research statement", "language": "English",
                "label": label, "annotation_status": "adjudicated", "evidence_id": f"E_{sid}",
                "include_for_training": False, "include_for_multiclass_training": True,
                "final_adjudication_status": "resolved", "reviewer_count": 2,
                "adjudicator_id": "ADJ01", "resolution_rationale": "Synthetic test rationale.",
                "resolved_at_utc": "2026-01-01T00:00:00Z",
            })
            features.append({"statement_id": sid, "speaker_id": speaker, "f1": center + idx * 0.01})

    statements_path = tmp_path / "statements.csv"
    features_path = tmp_path / "features.csv"
    pd.DataFrame(statements).to_csv(statements_path, index=False)
    pd.DataFrame(features).to_csv(features_path, index=False)
    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(modeling, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(modeling, "load_config", lambda: {"random_state": 9, "au_features": ["f1"], "liwc_features": [], "efficientnet_features": []})
    monkeypatch.setattr(modeling, "_feature_sets", lambda cfg: {"test_features": ["f1"]})

    def tiny_forest(**kwargs):
        kwargs["n_estimators"] = 12
        kwargs["n_jobs"] = 1
        return SklearnRandomForest(**kwargs)

    monkeypatch.setattr(modeling, "RandomForestClassifier", tiny_forest)
    result = modeling.train_three_class_random_forest(statements_path, features_path, min_speakers_per_class=3)
    assert result["status"] == "completed_with_variant_results"
    assert result["variants"]["test_features"]["status"] == "trained"

    bundle_path = tmp_path / "models" / "multiclass_random_forest__test_features.joblib"
    assert bundle_path.exists()
    bundle = modeling.joblib.load(bundle_path)
    assert set(bundle["class_mapping"]) == {"verified_truth", "verified_falsehood", "indeterminate"}
    pred_result = modeling.predict(bundle_path, {"f1": 10.0})
    assert pred_result["predicted_class_display"] in {
        "Predicted Truth", "Predicted Falsehood", "Predicted Indeterminate"
    }
    assert set(pred_result["model_scores_uncalibrated"]) == {
        "Predicted Truth", "Predicted Falsehood", "Predicted Indeterminate"
    }
    low_margin_result = modeling.predict(bundle_path, {"f1": 10.0}, abstain_margin=1.0)
    assert low_margin_result["abstain"] is True
    assert low_margin_result["predicted_class_display"] in {
        "Predicted Truth", "Predicted Falsehood", "Predicted Indeterminate"
    }
    summary = json.loads((tmp_path / "results" / "evaluation_summary.json").read_text())
    assert "three_class_random_forest" in summary
