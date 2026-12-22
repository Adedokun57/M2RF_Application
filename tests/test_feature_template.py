from pathlib import Path
import pandas as pd
from src.schema import ROOT, load_config


def test_feature_template_matches_configured_schema():
    config = load_config()
    columns = pd.read_csv(ROOT / "data" / "templates" / "features.csv", nrows=0).columns.tolist()
    expected = ["statement_id", "speaker_id"] + config["au_features"] + config["liwc_features"]
    assert columns == expected
    assert len(config["au_features"]) == 17
    assert len(config["liwc_features"]) == 18


def test_configured_au_set_matches_original_thesis_list():
    config = load_config()
    assert config["au_features"] == [
        "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09",
        "AU10", "AU12", "AU14", "AU15", "AU20", "AU23", "AU24",
        "AU25", "AU26", "AU45",
    ]
