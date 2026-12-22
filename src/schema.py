from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "settings.json"

def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

def required_statement_columns():
    return ["statement_id", "speaker_id", "interview_id", "cohort", "statement_start_seconds", "statement_end_seconds", "transcript", "language", "label", "annotation_status", "evidence_id", "include_for_training"]

def validate_statements(df: pd.DataFrame, require_adjudicated: bool = True):
    issues = []
    missing = [c for c in required_statement_columns() if c not in df.columns]
    if missing:
        return [f"Missing required columns: {', '.join(missing)}"]
    if df["statement_id"].isna().any() or df["statement_id"].duplicated().any():
        issues.append("statement_id must be populated and unique.")
    if df["speaker_id"].isna().any() or (df["speaker_id"].astype(str).str.strip() == "").any():
        issues.append("Every statement must have a pseudonymous speaker_id.")
    valid_labels = {"verified_truth", "verified_falsehood", "indeterminate"}
    unknown = sorted(set(df["label"].dropna().astype(str)) - valid_labels)
    if unknown:
        issues.append(f"Unsupported labels: {unknown}. Use verified_truth, verified_falsehood, or indeterminate.")
    valid_annotation_status = {"pending", "annotated", "adjudicated"}
    invalid_statuses = sorted(set(df["annotation_status"].dropna().astype(str).str.lower()) - valid_annotation_status)
    if invalid_statuses:
        issues.append(f"Unsupported annotation_status values: {invalid_statuses}. Use pending, annotated or adjudicated.")
    if require_adjudicated and df["annotation_status"].fillna("").astype(str).str.lower().ne("adjudicated").any():
        issues.append("All records included for supervised analysis must have annotation_status='adjudicated'.")
    evidence_missing = df["evidence_id"].isna() | (df["evidence_id"].astype(str).str.strip() == "")
    if require_adjudicated and evidence_missing.any():
        issues.append("Each adjudicated statement requires an evidence_id, including an explicit record explaining indeterminate status.")
    start = pd.to_numeric(df["statement_start_seconds"], errors="coerce")
    end = pd.to_numeric(df["statement_end_seconds"], errors="coerce")
    if start.isna().any() or end.isna().any() or (start < 0).any() or (end <= start).any():
        issues.append("Statement timestamps must be numeric, non-negative, and end later than start.")
    return issues

def training_rows(statements: pd.DataFrame):
    flag = statements["include_for_training"].astype(str).str.lower().isin(["true", "1", "yes"])
    return statements.loc[flag & statements["label"].isin(["verified_truth", "verified_falsehood"])].copy()


def multiclass_training_rows(statements: pd.DataFrame):
    """Rows explicitly cleared for three-class, adjudicated evidence-status training."""
    if "include_for_multiclass_training" not in statements.columns:
        return statements.iloc[0:0].copy()
    flag = statements["include_for_multiclass_training"].astype(str).str.lower().isin(["true", "1", "yes"])
    resolved = statements.get("final_adjudication_status", pd.Series("", index=statements.index)).astype(str).str.lower().eq("resolved")
    adjudicated = statements["annotation_status"].astype(str).str.lower().eq("adjudicated")
    reviewer_count = pd.to_numeric(statements.get("reviewer_count", pd.Series(0, index=statements.index)), errors="coerce").fillna(0)
    adjudicator = statements.get("adjudicator_id", pd.Series("", index=statements.index)).astype(str).str.strip().ne("")
    rationale = statements.get("resolution_rationale", pd.Series("", index=statements.index)).astype(str).str.strip().ne("")
    resolved_at = statements.get("resolved_at_utc", pd.Series("", index=statements.index)).astype(str).str.strip().ne("")
    valid = statements["label"].isin(["verified_truth", "verified_falsehood", "indeterminate"])
    return statements.loc[flag & resolved & adjudicated & reviewer_count.ge(2) & adjudicator & rationale & resolved_at & valid].copy()


MOTIVE_LABELS = {
    "truth": "Predicted Truth",
    "intentional_lie": "Predicted Lie",
    "uncertain_unintentional_falsehood": "Predicted Uncertain",
}


def motive_training_rows(statements: pd.DataFrame):
    """Return only independently reviewed and resolved motive-labelled cases.

    Truth must correspond to a verified-true factual claim. Intentional Lie and
    Uncertain/non-deliberate falsehood must correspond to verified-false claims.
    Unknown motive is retained in the project but excluded from supervised M2RF.
    """
    required = {
        "include_for_m2rf_training", "motive_label", "motive_adjudication_status",
        "motive_reviewer_count", "motive_adjudicator_id", "motive_resolution_rationale",
        "motive_evidence_reference", "motive_resolved_at_utc", "label", "annotation_status",
    }
    if not required.issubset(statements.columns):
        return statements.iloc[0:0].copy()
    flag = statements["include_for_m2rf_training"].astype(str).str.lower().isin(["true", "1", "yes"])
    resolved = statements["motive_adjudication_status"].astype(str).str.lower().eq("resolved")
    adjudicated = statements["annotation_status"].astype(str).str.lower().eq("adjudicated")
    reviewers = pd.to_numeric(statements["motive_reviewer_count"], errors="coerce").fillna(0)
    adjudicator = statements["motive_adjudicator_id"].astype(str).str.strip().ne("")
    rationale = statements["motive_resolution_rationale"].astype(str).str.strip().ne("")
    resolved_at = statements["motive_resolved_at_utc"].astype(str).str.strip().ne("")
    valid_motive = statements["motive_label"].isin(MOTIVE_LABELS)
    motive_reference = statements["motive_evidence_reference"].astype(str).str.strip()
    motive_reference_ok = statements["motive_label"].eq("truth") | motive_reference.ne("")
    aligned = (
        (statements["motive_label"].eq("truth") & statements["label"].eq("verified_truth"))
        | (statements["motive_label"].isin(["intentional_lie", "uncertain_unintentional_falsehood"]) & statements["label"].eq("verified_falsehood"))
    )
    return statements.loc[flag & resolved & adjudicated & reviewers.ge(2) & adjudicator & rationale & resolved_at & valid_motive & motive_reference_ok & aligned].copy()
