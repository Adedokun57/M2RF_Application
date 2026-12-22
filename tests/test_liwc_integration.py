import pandas as pd
import pytest
from src.liwc_integration import prepare_liwc_export, export_statement_texts, LIWCImportError
from src.schema import load_config


def make_export(ids=True):
    cfg = load_config()
    data = {}
    if ids:
        data["statement_id"] = ["S001", "S002"]
        data["speaker_id"] = ["P001", "P002"]
    for i, category in enumerate(cfg["liwc_features"]):
        data[f"%{category.title()}"] = [float(i + 1), float(i + 2)]
    return pd.DataFrame(data)


def test_import_preserves_values_and_no_zero_fill():
    source = make_export()
    result, metadata = prepare_liwc_export(source)
    assert len(result) == 2
    assert result.loc[0, "first_person_pronoun"] == 1.0
    assert result.loc[1, "friend"] == 19.0
    assert "No tokenization" in metadata["transformations"]


def test_missing_category_is_error_not_zero_vector():
    source = make_export().drop(columns=["%Negemo"])
    with pytest.raises(LIWCImportError, match="Missing LIWC category"):
        prepare_liwc_export(source)


def test_reject_duplicate_mapped_columns():
    source = make_export()
    cfg = load_config()
    mapping = {c: f"%{c.title()}" for c in cfg["liwc_features"]}
    mapping["anx"] = "%Negemo"
    with pytest.raises(LIWCImportError, match="mapped to more than one"):
        prepare_liwc_export(source, column_map=mapping)


def test_explicit_key_map_joins_records_not_row_order():
    source = make_export(ids=False)
    source.insert(0, "Document", ["S002.txt", "S001.txt"])
    key_map = pd.DataFrame({
        "liwc_record_id": ["S001.txt", "S002.txt"],
        "statement_id": ["S001", "S002"],
        "speaker_id": ["P001", "P002"],
    })
    result, _ = prepare_liwc_export(source, key_map, "Document")
    assert result.statement_id.tolist() == ["S002", "S001"]
    assert result.speaker_id.tolist() == ["P002", "P001"]


def test_export_transcripts_retains_stop_words(tmp_path):
    statements = pd.DataFrame({
        "statement_id": ["S001"], "speaker_id": ["P001"],
        "transcript": ["This is a statement and it has stop words."],
    })
    path = tmp_path / "statements.csv"
    statements.to_csv(path, index=False)
    key_path = export_statement_texts(path, tmp_path / "liwc_inputs")
    text = (tmp_path / "liwc_inputs" / "S001.txt").read_text(encoding="utf-8")
    assert "This is a statement and it has stop words." == text
    assert key_path.exists()


def test_liwc_provenance_merge_preserves_earlier_partial_batches_and_invalidates_unkeyed_rows():
    from src.liwc_integration import merge_liwc_provenance_keys

    existing = pd.DataFrame([
        {"statement_id": "S001", "speaker_id": "SPK_A", "transcript_sha256": "a" * 64, "interview_id": "INT01"},
        {"statement_id": "S002", "speaker_id": "SPK_A", "transcript_sha256": "b" * 64, "interview_id": "INT01"},
    ])
    incoming = pd.DataFrame([
        {"statement_id": "S003", "speaker_id": "SPK_B", "transcript_sha256": "c" * 64},
    ])
    merged = merge_liwc_provenance_keys(existing, incoming, {"S003"}, "INT01")
    assert set(merged.statement_id) == {"S001", "S002", "S003"}

    # An unkeyed replacement of S002 must remove its earlier hash rather than
    # allowing the pilot report to claim that the new scores match an old text.
    merged2 = merge_liwc_provenance_keys(merged, None, {"S002"}, "INT01")
    assert set(merged2.statement_id) == {"S001", "S003"}
