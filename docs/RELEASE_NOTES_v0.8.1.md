# Release Notes — v0.8.1

## Purpose

This is a focused interface, prediction-selection, reporting and documentation alignment release. It does not change the underlying M2RF research ontology or the five-algorithm training method.

## Primary M2RF is now unmistakable

- Main app title, top-of-page class banner, model-training page and prediction page foreground one primary task: Truth / Intentional Lie / Uncertain (non-deliberate falsehood).
- The only valid primary display outputs are Predicted Truth, Predicted Lie and Predicted Uncertain.
- `motive_unresolved` remains an internal review status, not a fourth model class.

## Training and prediction selection

- The factual evidence tab is labelled **Factual evidence audit** to distinguish internal evidence statuses from the primary motive classes.
- Primary M2RF training is the main action in the model-training tab.
- The primary prediction selector contains only the M2RF Random Forest bundle.
- Only the primary Random Forest bundle appears in the primary prediction selector.
- The four M2RF benchmark comparators (SVM, XGBoost, CatBoost and LightGBM) and the optional binary/evidence-status models remain available in a separate, collapsed supporting-experiments section.
- Supporting models cannot be selected accidentally as primary M2RF bundles.

## Reporting

- Primary training results display only the three M2RF classes.
- Primary M2RF JSON reports are downloadable separately.
- The primary statement/evidence report joins only M2RF predictions.
- Primary prediction history and supporting prediction history have separate downloads.
- Saved supporting summaries are placed in a separate collapsed section.

## Tests

- Added model-registry tests verifying primary/supporting bundle separation and the strict three-output contract.
- Previous workflows and model implementations are retained.

## Preserved limitations

- No actual research dataset or performance scores are included.
- The original 89-participant and 3,720-frame records must be provided by the researcher.
- The five additional LIWC fields remain provisional until verified against the original source export.
- AU45 may require human FACS or validated external coding.
- Reviewer IDs remain manually entered and are not authenticated accounts.
- Model predictions remain exploratory research outputs, not proof of individual intent or deception.
