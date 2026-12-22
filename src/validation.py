from pathlib import Path
import pandas as pd
from .schema import ROOT, validate_statements

def validate_project(statements_path=None, features_path=None):
    statements_path = Path(statements_path or ROOT / "data" / "templates" / "statements.csv")
    features_path = Path(features_path or ROOT / "data" / "templates" / "features.csv")
    report = {"statements_file": str(statements_path), "features_file": str(features_path), "issues": [], "warnings": []}
    if not statements_path.exists(): report["issues"].append("Statements manifest file not found."); return report
    if not features_path.exists(): report["issues"].append("Feature file not found."); return report
    s, f = pd.read_csv(statements_path), pd.read_csv(features_path)
    report["issues"].extend(validate_statements(s, require_adjudicated=False))
    selected = s.loc[s.get("include_for_training", pd.Series(False, index=s.index)).astype(str).str.lower().isin(["true", "1", "yes"])]
    if not selected.empty:
        training_issues = validate_statements(selected, require_adjudicated=True)
        report["issues"].extend([f"Training-eligible rows: {issue}" for issue in training_issues])
    if not {"statement_id", "speaker_id"}.issubset(f.columns): report["issues"].append("Features require statement_id and speaker_id.")
    else:
        if f.statement_id.duplicated().any(): report["issues"].append("Duplicate statement_id in feature file.")
        missing = sorted(set(s.statement_id) - set(f.statement_id))
        extra = sorted(set(f.statement_id) - set(s.statement_id))
        if missing: report["warnings"].append(f"{len(missing)} statements have no feature row yet.")
        if extra: report["warnings"].append(f"{len(extra)} feature rows do not match the statement manifest.")
        merged = s.merge(f[["statement_id","speaker_id"]], on="statement_id", suffixes=("_manifest","_features"))
        if (merged.speaker_id_manifest != merged.speaker_id_features).any(): report["issues"].append("speaker_id mismatch between manifest and feature table.")
    return report
