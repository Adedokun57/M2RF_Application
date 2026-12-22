# Release notes — v0.3.0

## Main change

The application now provides a locally integrated interview-to-feature-to-model workflow. It replaces the former upload-only/manual-numeric-prediction dashboard sequence.

## Added

- Interview/video registration with a local Windows file path or video upload.
- Interview selection and video review.
- Editable timestamped statement segments and transcripts.
- Per-statement manual face/speaker correspondence review gate before AU extraction.
- Interview-level AU extraction orchestration, quality thresholds and persistent audit records.
- Interview-specific LIWC text export, document key map, CSV import, column mapping and provenance capture.
- Automatic outer-join of AU and LIWC feature sources while preserving missing values.
- Feature coverage inspection and export within the selected interview.
- Model training from persisted project files rather than repeated CSV uploads.
- Prediction from a selected statement's saved feature vector; manual numeric entry removed.
- Model and evaluation invalidation after research data changes.
- Stale modality feature invalidation after statement metadata/transcript changes.

## Safeguards

- Video AU processing requires researcher-declared acceptable rights and ethics status.
- AU extraction is skipped for segments without a manual face/speaker review confirmation.
- Single-face frame detection is not represented as automatic identity recognition.
- Missing AU/LIWC values are not zero-filled.
- Prediction is blocked below the configured feature coverage threshold.
- Draft/pending statements may remain in the project; only adjudicated and evidence-referenced verified truth/falsehood statements explicitly selected for training enter binary supervised training.

## Verification

- Python compilation passed.
- 18 automated tests passed at the initial v0.3.0 feature release.
- Workflow orchestration is unit-tested, with a mocked facial extractor for tests that need to avoid loading real video models.
- Interactive Streamlit UI and actual Py-Feat model execution were not launched in this build environment because Streamlit and the Py-Feat video stack are not installed here. Complete Windows verification on the target computer is still required.

## Outstanding

- Install and test Py-Feat on the target Windows computer with a cleared pilot video and review the actual downloaded model-weight licence.
- Confirm the 16-AU schema and AU45 omission in the approved research protocol.
- Use licensed LIWC output with documented dictionary/version/settings.
- Implement role-based access, stronger encryption and a complete audit trail if multiple researchers need account-level access.
- Add annotation reliability, source-aware external validation, cluster-aware uncertainty estimates, statistical paired comparisons and calibration before thesis-grade conclusions.
