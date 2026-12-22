"""Inter-rater reliability utilities for nominal evidence-status annotations.

The utilities operate on the latest annotation from each reviewer for each
statement. Original annotation history is retained separately by the project
persistence layer.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

VALID_LABELS = ("verified_truth", "verified_falsehood", "indeterminate")


def latest_ratings(annotations: pd.DataFrame, valid_labels=None) -> pd.DataFrame:
    """Return the latest valid rating for each statement/reviewer pair."""
    required = {"statement_id", "reviewer_id", "label", "annotation_timestamp_utc"}
    missing = required - set(annotations.columns)
    if missing:
        raise ValueError(f"Reviewer annotation data is missing columns: {sorted(missing)}")
    frame = annotations.copy()
    allowed_labels = tuple(valid_labels) if valid_labels is not None else VALID_LABELS
    frame["statement_id"] = frame.statement_id.astype(str).str.strip()
    frame["reviewer_id"] = frame.reviewer_id.astype(str).str.strip()
    frame["label"] = frame.label.astype(str).str.strip()
    frame = frame[
        frame.statement_id.ne("")
        & frame.reviewer_id.ne("")
        & frame.label.isin(allowed_labels)
    ].copy()
    if frame.empty:
        return frame
    frame["_timestamp"] = pd.to_datetime(
        frame.annotation_timestamp_utc, errors="coerce", utc=True
    )
    # Stable sorting makes the last row the deterministic tie-break if timestamps match.
    frame = frame.sort_values(["_timestamp"], kind="stable")
    return frame.drop_duplicates(["statement_id", "reviewer_id"], keep="last").drop(columns=["_timestamp"])


def _krippendorff_alpha_nominal(wide: pd.DataFrame) -> float:
    """Compute Krippendorff's alpha for nominal data with missing ratings."""
    total_pairs = 0.0
    observed_disagreement_pairs = 0.0
    denominator_pairs = 0.0
    for _, row in wide.iterrows():
        values = [str(v) for v in row.tolist() if pd.notna(v) and str(v) != ""]
        n = len(values)
        if n < 2:
            continue
        counts = pd.Series(values).value_counts().to_dict()
        denominator_pairs += n * (n - 1)
        observed_disagreement_pairs += n * (n - 1) - sum(c * (c - 1) for c in counts.values())
        total_pairs += n * (n - 1)
    if total_pairs == 0:
        return float("nan")

    # Reconstruct category marginals from all observed ratings.
    observed_values = [str(v) for v in wide.to_numpy().ravel() if pd.notna(v) and str(v) != ""]
    n_total = len(observed_values)
    if n_total < 2:
        return float("nan")
    marginals = pd.Series(observed_values).value_counts().to_dict()
    # Observed disagreement from ordered, non-identical pairs within units.
    do = observed_disagreement_pairs / denominator_pairs if denominator_pairs else float("nan")

    total_ordered_pairs = n_total * (n_total - 1)
    expected_agreement_pairs = sum(c * (c - 1) for c in marginals.values())
    de = (total_ordered_pairs - expected_agreement_pairs) / total_ordered_pairs
    if pd.isna(do) or de == 0:
        return float("nan")
    return float(1.0 - (do / de))


def calculate_reliability(annotations: pd.DataFrame, valid_labels=None) -> dict:
    """Calculate agreement plus kappa/alpha using latest independent ratings.

    Exactly two reviewers are measured with Cohen's kappa. Three or more
    reviewers are measured with Krippendorff's alpha (nominal). The observed
    agreement is reported for both cases.
    """
    allowed_labels = tuple(valid_labels) if valid_labels is not None else VALID_LABELS
    latest = latest_ratings(annotations, valid_labels=allowed_labels)
    if latest.empty:
        return {
            "status": "insufficient_data", "reviewer_count": 0,
            "statement_count": 0, "complete_statement_count": 0,
            "percent_exact_agreement": None, "measure": None, "coefficient": None,
            "interpretation": "No valid reviewer ratings are available.",
        }
    wide = latest.pivot(index="statement_id", columns="reviewer_id", values="label")
    reviewer_ids = sorted(wide.columns.astype(str).tolist())
    complete = wide.dropna(thresh=2)
    exact = complete.nunique(axis=1, dropna=True).eq(1) if not complete.empty else pd.Series(dtype=bool)
    agreement_pct = float(exact.mean() * 100) if len(exact) else None

    if len(reviewer_ids) == 2:
        pair = wide.dropna(subset=reviewer_ids)
        coefficient = (
            float(cohen_kappa_score(pair[reviewer_ids[0]], pair[reviewer_ids[1]], labels=list(allowed_labels)))
            if len(pair) >= 2 else float("nan")
        )
        measure = "Cohen's kappa"
        complete_count = int(len(pair))
    elif len(reviewer_ids) >= 3:
        coefficient = _krippendorff_alpha_nominal(wide)
        measure = "Krippendorff's alpha (nominal)"
        complete_count = int(len(complete))
    else:
        coefficient = float("nan")
        measure = "Not estimable"
        complete_count = int(len(complete))

    if pd.isna(coefficient):
        status = "insufficient_or_constant_ratings"
        value = None
        interpretation = "The coefficient could not be estimated reliably; check rating coverage and category variation."
    else:
        status = "calculated"
        value = float(coefficient)
        interpretation = "Descriptive chance-corrected agreement. Interpret alongside category prevalence, sample size and the study protocol; do not treat a threshold as proof of annotation validity."
    return {
        "status": status,
        "reviewer_count": int(len(reviewer_ids)),
        "reviewer_ids": reviewer_ids,
        "statement_count": int(wide.shape[0]),
        "complete_statement_count": complete_count,
        "percent_exact_agreement": agreement_pct,
        "measure": measure,
        "coefficient": value,
        "interpretation": interpretation,
    }
