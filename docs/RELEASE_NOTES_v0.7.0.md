# Release notes — v0.7.0

## Main additions

- Independent reviewer annotation workspace with append-only rating history.
- Cohen's kappa for exactly two reviewers and nominal Krippendorff's alpha for three or more reviewers; latest reviewer rating per statement is used for reliability while old ratings remain in the audit file.
- Exact percentage agreement, rating coverage and reviewer counts.
- Formal disagreement-resolution form requiring at least two distinct reviewers and documenting adjudicator, resolution method, rationale and final evidence source.
- Separate persistent resolution history and statement-level final adjudication status.
- Separate include flags for binary and multiclass model datasets.
- A standalone three-class Random Forest training workflow alongside existing binary models.
- Required model output labels: `Predicted Truth`, `Predicted Falsehood`, and `Predicted Indeterminate`.
- Speaker-independent outer test split and grouped inner cross-validation for three-class feature variants.
- Prediction exports now store the model type, display label and low-score-separation warning separately from the evidence label.

## Class eligibility

| Final evidence status | Binary Truth/Falsehood | Three-class Random Forest |
|---|---:|---:|
| Truth (T) | Eligible when explicitly selected | Eligible when resolved and explicitly selected |
| Falsehood (F) | Eligible when explicitly selected | Eligible when resolved and explicitly selected |
| Indeterminate (I) | Never eligible | Eligible when resolved and explicitly selected |
| Unresolved | Excluded | Excluded |

## Important limitations

Reviewer IDs are local text profiles and are not authenticated logins. The app cannot enforce independent/blind rating or role-based access; this must be managed through the research protocol. Krippendorff's alpha is calculated for nominal categories and may be non-estimable when disagreement/category variation or rating coverage is insufficient. The three-class Indeterminate output means the model predicts the adjudicated evidence-status category; it does not infer an individual's psychological state or intentional uncertainty. A low model-score margin is reported separately and does not replace the predicted class.

All outputs are exploratory research results, not proof of truth or intentional deception and not suitable for consequential decisions.
