"""Motive-aware target and Random Forest adapter for the M2RF experiment.

This module adds domain-specific class validation and human-readable target
mapping around scikit-learn's RandomForestClassifier. It does not replace or
claim a novel tree-growing algorithm; the underlying ensemble remains the
standard, established Random Forest implementation.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

M2RF_CLASS_ORDER = (
    "truth",
    "intentional_lie",
    "uncertain_unintentional_falsehood",
)
M2RF_DISPLAY = {
    "truth": "Predicted Truth",
    "intentional_lie": "Predicted Lie",
    "uncertain_unintentional_falsehood": "Predicted Uncertain",
}
M2RF_CODE_TO_LABEL = {index: label for index, label in enumerate(M2RF_CLASS_ORDER)}
M2RF_LABEL_TO_CODE = {label: index for index, label in M2RF_CODE_TO_LABEL.items()}


class MotiveDrivenRandomForestClassifier(RandomForestClassifier):
    """Random Forest constrained to the three adjudicated M2RF target classes.

    The class validates that every fit contains Truth, Intentional Lie and
    Uncertain/non-deliberate falsehood. Prediction helpers return the stable
    domain labels. Standard Random Forest tree construction is unchanged.
    """

    def fit(self, X, y, sample_weight=None):  # noqa: D401 - sklearn-compatible signature
        values = np.asarray(y)
        observed = set(values.tolist())
        expected = set(M2RF_CODE_TO_LABEL)
        if observed != expected:
            raise ValueError(
                "M2RF requires all three encoded target classes {0, 1, 2}; "
                f"received {sorted(observed, key=str)}. Check motive adjudication and grouped folds."
            )
        super().fit(X, y, sample_weight=sample_weight)
        self.m2rf_class_order_ = list(M2RF_CLASS_ORDER)
        self.m2rf_display_mapping_ = dict(M2RF_DISPLAY)
        return self

    def predict_motive_labels(self, X) -> np.ndarray:
        """Return semantic target labels rather than encoded integers."""
        codes = self.predict(X)
        return np.asarray([M2RF_CODE_TO_LABEL[int(code)] for code in codes], dtype=object)

    def predict_display_labels(self, X) -> np.ndarray:
        """Return the application-facing outputs Predicted Truth/Lie/Uncertain."""
        labels = self.predict_motive_labels(X)
        return np.asarray([M2RF_DISPLAY[str(label)] for label in labels], dtype=object)
