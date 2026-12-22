"""Helpers for keeping the primary M2RF models separate from supporting models."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

PRIMARY_M2RF_PREFIX = "m2rf_motive__"


def split_model_paths(paths: Iterable[str | Path]) -> tuple[list[Path], list[Path]]:
    """Return (primary M2RF bundles, supporting/legacy bundles).

    Only the primary Random Forest bundle belongs in the primary list.
    Comparator algorithms and supporting evidence-status/binary bundles are
    kept outside that selector. The Random Forest is the default prediction model.
    """
    resolved = [Path(path) for path in paths]
    # The primary M2RF is the Random Forest model. The other four algorithms
    # are benchmark comparators and belong in the supporting selector.
    primary = [
        path for path in resolved
        if path.name.startswith(PRIMARY_M2RF_PREFIX) and "__random_forest__" in path.name
    ]
    supporting = [path for path in resolved if path not in primary]
    primary.sort(key=lambda path: (0 if "__random_forest__" in path.name else 1, path.name.lower()))
    supporting.sort(key=lambda path: path.name.lower())
    return primary, supporting


def is_primary_m2rf_bundle(bundle: dict) -> bool:
    """Identify a trained bundle by its persisted model_type metadata."""
    return (
        str(bundle.get("model_type", "")) == "m2rf_motive_multiclass_benchmark"
        and str(bundle.get("model_name", "")) == "random_forest"
    )


def validate_primary_m2rf_prediction(display_label: str) -> bool:
    """Only the three official M2RF display labels are valid primary outputs."""
    return display_label in {"Predicted Truth", "Predicted Lie", "Predicted Uncertain"}
