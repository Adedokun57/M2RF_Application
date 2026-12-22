"""Strict adapter for importing statement-level exports from licensed LIWC software.

This module deliberately does not implement a LIWC dictionary/parser. It accepts
only scores exported by a separately licensed LIWC product. Missing categories,
ambiguous IDs and duplicate statement rows are treated as errors, never as zeros.
"""
from __future__ import annotations

from pathlib import Path
import json
import re
import hashlib
from datetime import datetime, timezone
from typing import Mapping
import pandas as pd

from .schema import ROOT, load_config

KEYS = ["statement_id", "speaker_id"]

class LIWCImportError(ValueError):
    """Raised when an external LIWC export cannot be safely aligned."""


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower().lstrip("%"))


def export_statement_texts(statements_path: str | Path, output_dir: str | Path) -> Path:
    """Write one unmodified UTF-8 transcript per statement for licensed LIWC analysis.

    Returns the path to a key map. Text is deliberately not token-filtered and
    stop words are retained. The statement ID is used as the filename stem.
    """
    df = pd.read_csv(statements_path, dtype={"statement_id": str, "speaker_id": str})
    required = {"statement_id", "speaker_id", "transcript"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise LIWCImportError(f"Statement manifest missing required columns: {missing}")
    if df["statement_id"].isna().any() or df["statement_id"].duplicated().any():
        raise LIWCImportError("statement_id values must be present and unique.")
    if df["speaker_id"].isna().any() or df["transcript"].isna().any():
        raise LIWCImportError("speaker_id and transcript must be populated for every exported statement.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    key_rows = []
    for row in df.itertuples(index=False):
        sid = str(getattr(row, "statement_id"))
        speaker = str(getattr(row, "speaker_id"))
        # Keep filenames portable and prevent directory traversal.
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", sid):
            raise LIWCImportError(f"Unsafe statement_id for a text filename: {sid!r}. Use a portable pseudonymous ID.")
        text = str(getattr(row, "transcript"))
        if not text.strip():
            raise LIWCImportError(f"Transcript is empty for statement_id={sid}.")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        (out / f"{sid}.txt").write_text(text, encoding="utf-8")
        # LIWC products/export settings may report a document ID with or
        # without the .txt suffix. Register both exact identifiers; the import
        # step still performs an explicit ID join and rejects duplicate exports.
        key_rows.append({"liwc_record_id": sid, "statement_id": sid, "speaker_id": speaker, "transcript_sha256": digest})
        key_rows.append({"liwc_record_id": f"{sid}.txt", "statement_id": sid, "speaker_id": speaker, "transcript_sha256": digest})

    key_path = out / "liwc_key_map.csv"
    pd.DataFrame(key_rows).to_csv(key_path, index=False)
    return key_path


def prepare_liwc_export(
    export: pd.DataFrame,
    key_map: pd.DataFrame | None = None,
    record_column: str | None = None,
    column_map: Mapping[str, str] | None = None,
    provenance: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Convert an exported LIWC table to strict statement-level feature schema.

    `column_map` maps configured canonical category -> exact source export column.
    If IDs are not embedded in the LIWC export, provide key_map with columns
    liwc_record_id, statement_id, speaker_id and set record_column to the export
    column containing the matching record/file/document identifier.
    """
    cfg = load_config()
    categories = list(cfg["liwc_features"])
    df = export.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if set(KEYS).issubset(df.columns):
        if key_map is not None:
            raise LIWCImportError("The LIWC export already contains statement_id and speaker_id; do not provide a second key map.")
        keyed = df
    else:
        if key_map is None:
            raise LIWCImportError("LIWC export must include statement_id and speaker_id, or you must provide a key-map CSV.")
        if not record_column or record_column not in df.columns:
            raise LIWCImportError("Select the export column containing the LIWC document/record identifier.")
        needed = {"liwc_record_id", "statement_id", "speaker_id"}
        if not needed.issubset(key_map.columns):
            raise LIWCImportError(f"Key map must contain columns: {sorted(needed)}")
        if key_map["liwc_record_id"].duplicated().any():
            raise LIWCImportError("liwc_record_id must be unique in the key map.")
        if df[record_column].astype(str).duplicated().any():
            raise LIWCImportError("LIWC export contains duplicate document/record IDs.")
        keyed = df.merge(key_map[list(needed)], left_on=record_column, right_on="liwc_record_id", how="left", validate="one_to_one")
        if keyed["statement_id"].isna().any() or keyed["speaker_id"].isna().any():
            unknown = keyed.loc[keyed.statement_id.isna(), record_column].astype(str).tolist()[:10]
            raise LIWCImportError(f"Some LIWC records did not match the key map. Unmatched IDs (first 10): {unknown}")

    mapping = dict(column_map or {})
    normalized_lookup = {_norm(c): c for c in keyed.columns}
    resolved = {}
    for category in categories:
        source_col = mapping.get(category)
        if source_col is None:
            source_col = normalized_lookup.get(_norm(category))
        if source_col is None or source_col not in keyed.columns:
            raise LIWCImportError(
                f"Missing LIWC category '{category}'. Map it explicitly to the corresponding column in the licensed LIWC export."
            )
        resolved[category] = source_col

    if len(set(resolved.values())) != len(resolved):
        raise LIWCImportError("The same export column has been mapped to more than one LIWC category. Review the category mappings.")

    result = keyed[KEYS].copy()
    if result[KEYS].isna().any().any() or (result[KEYS].astype(str).apply(lambda c: c.str.strip()).eq("")).any().any():
        raise LIWCImportError("Imported LIWC output contains blank statement_id or speaker_id values.")
    if result["statement_id"].astype(str).duplicated().any():
        raise LIWCImportError("More than one LIWC row maps to a statement. Export one row per statement or aggregate using a pre-specified rule.")

    missing_counts = {}
    for category, source_col in resolved.items():
        values = pd.to_numeric(keyed[source_col], errors="coerce")
        if values.notna().sum() == 0:
            raise LIWCImportError(f"LIWC feature '{category}' ({source_col}) contains no numeric values.")
        result[category] = values
        missing_counts[category] = int(values.isna().sum())

    metadata = {
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_export_columns": resolved,
        "rows": int(len(result)),
        "categories": categories,
        "missing_values_by_category": missing_counts,
        "transformations": "No tokenization, stop-word removal, normalization, rescaling or zero-filling performed by this importer; numeric export values preserved.",
        "liwc_provenance": dict(provenance or {}),
        "provenance_warning": "The application does not verify the LIWC licence, product version, dictionary or analysis settings. Record and verify these independently.",
    }
    return result, metadata


def import_liwc_csv(
    export_path: str | Path,
    output_path: str | Path,
    key_map_path: str | Path | None = None,
    record_column: str | None = None,
    column_map: Mapping[str, str] | None = None,
    provenance: Mapping[str, str] | None = None,
) -> tuple[Path, Path]:
    export = pd.read_csv(export_path, dtype=str)
    key_map = pd.read_csv(key_map_path, dtype=str) if key_map_path else None
    features, metadata = prepare_liwc_export(export, key_map, record_column, column_map, provenance)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(out, index=False)
    meta_path = out.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out, meta_path


def merge_liwc_provenance_keys(
    existing: pd.DataFrame | None,
    incoming: pd.DataFrame | None,
    imported_statement_ids: set[str] | list[str],
    interview_id: str,
) -> pd.DataFrame:
    """Merge transcript-hash provenance without discarding earlier partial batches.

    Incoming records replace existing provenance only for statement IDs included
    in the current LIWC import. If the current import has no verifiable key row,
    that statement's previous hash is removed so the pilot report cannot falsely
    label an older transcript hash as provenance for the new scores.
    """
    required = {"statement_id", "speaker_id", "transcript_sha256"}
    imported_ids = {str(value).strip() for value in imported_statement_ids}
    old = existing.copy() if existing is not None else pd.DataFrame(columns=sorted(required | {"interview_id"}))
    new = incoming.copy() if incoming is not None else pd.DataFrame(columns=sorted(required | {"interview_id"}))

    def normalise(frame: pd.DataFrame, source_name: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(columns=sorted(required | {"interview_id"}))
        missing = required - set(frame.columns)
        if missing:
            raise LIWCImportError(f"{source_name} provenance is missing columns: {sorted(missing)}")
        result = frame[list(required)].copy()
        for column in required:
            result[column] = result[column].astype(str).str.strip()
        result["interview_id"] = str(interview_id)
        result = result.loc[
            result.statement_id.ne("")
            & result.speaker_id.ne("")
            & result.transcript_sha256.str.fullmatch(r"[0-9a-fA-F]{64}", na=False)
        ].copy()
        if result.statement_id.duplicated().any():
            grouped = result.groupby("statement_id").agg(
                speakers=("speaker_id", "nunique"), hashes=("transcript_sha256", "nunique")
            )
            inconsistent = grouped.index[(grouped.speakers > 1) | (grouped.hashes > 1)].tolist()
            if inconsistent:
                raise LIWCImportError(
                    f"Conflicting {source_name} provenance rows for statement IDs: {inconsistent[:10]}"
                )
            result = result.drop_duplicates("statement_id", keep="last")
        return result

    old = normalise(old, "Existing")
    new = normalise(new, "Incoming")
    # Replace the prior key only for statements touched by this import.
    old = old.loc[~old.statement_id.isin(imported_ids)]
    new = new.loc[new.statement_id.isin(imported_ids)]
    combined = pd.concat([old, new], ignore_index=True)
    if combined.statement_id.duplicated().any():
        raise LIWCImportError("LIWC provenance merge produced duplicate statement IDs.")
    return combined.sort_values("statement_id").reset_index(drop=True)
