import pandas as pd
from src.schema import validate_statements

def valid_row():
    return {"statement_id":"S001","speaker_id":"P001","interview_id":"I001","cohort":"consented","statement_start_seconds":1,"statement_end_seconds":4,"transcript":"The event happened.","language":"English","label":"verified_truth","annotation_status":"adjudicated","evidence_id":"E001","include_for_training":True}

def test_valid_statement_manifest():
    assert validate_statements(pd.DataFrame([valid_row()])) == []

def test_requires_adjudication_and_evidence():
    row=valid_row(); row["annotation_status"]="pending"; row["evidence_id"]=""
    issues=validate_statements(pd.DataFrame([row]))
    assert any("adjudicated" in x for x in issues)
    assert any("evidence_id" in x for x in issues)

def test_indeterminate_is_valid_annotation_outcome():
    row=valid_row(); row["label"]="indeterminate"; row["include_for_training"]=False
    assert validate_statements(pd.DataFrame([row])) == []
