from pathlib import Path

from src.model_registry import (
    is_primary_m2rf_bundle,
    split_model_paths,
    validate_primary_m2rf_prediction,
)


def test_only_primary_m2rf_random_forest_is_separated_from_benchmark_and_supporting_models():
    paths = [
        Path("models/multiclass_random_forest__multimodal.joblib"),
        Path("models/m2rf_motive__xgboost__original_17_au_plus_18_liwc.joblib"),
        Path("models/m2rf_motive__random_forest__original_17_au_plus_18_liwc.joblib"),
        Path("models/binary__random_forest.joblib"),
    ]
    primary, supporting = split_model_paths(paths)
    assert [p.name for p in primary] == [
        "m2rf_motive__random_forest__original_17_au_plus_18_liwc.joblib",
    ]
    assert {p.name for p in supporting} == {
        "m2rf_motive__xgboost__original_17_au_plus_18_liwc.joblib",
        "multiclass_random_forest__multimodal.joblib",
        "binary__random_forest.joblib",
    }


def test_primary_model_metadata_is_identified_correctly():
    assert is_primary_m2rf_bundle({"model_type": "m2rf_motive_multiclass_benchmark", "model_name": "random_forest"})
    assert not is_primary_m2rf_bundle({"model_type": "multiclass_random_forest", "model_name": "random_forest"})
    assert not is_primary_m2rf_bundle({"model_type": "m2rf_motive_multiclass_benchmark", "model_name": "xgboost"})


def test_primary_m2rf_accepts_only_three_official_outputs():
    assert validate_primary_m2rf_prediction("Predicted Truth")
    assert validate_primary_m2rf_prediction("Predicted Lie")
    assert validate_primary_m2rf_prediction("Predicted Uncertain")
    assert not validate_primary_m2rf_prediction("Predicted Falsehood")
    assert not validate_primary_m2rf_prediction("Predicted Indeterminate")
    assert not validate_primary_m2rf_prediction("Motive unresolved")
