# Release Notes — v0.8.0

## Motive-aware M2RF and original-study schema alignment

### Primary research target
- The primary experiment is now explicitly motive-driven with three adjudicated targets: Truth, Intentional Lie and Uncertain/non-deliberate falsehood.
- Required model outputs: Predicted Truth, Predicted Lie and Predicted Uncertain.
- `motive_unresolved` remains a separate audit/review state and is excluded from M2RF model fitting.
- Factual evidence status is stored separately from motive assessment and model prediction.
- Intentional Lie and Uncertain motive ratings require written independent evidence-based rationale. M2RF inclusion requires at least two valid independent motive ratings and a documented adjudicator resolution.

### Original feature and cohort specifications
- Configured the thesis's 17 AUs: AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15, AU20, AU23, AU24, AU25, AU26 and AU45.
- Current Py-Feat Detectorv2 may omit AU45 (blink); the app preserves AU45 as missing rather than substituting another AU. Human FACS or validated external coding with provenance can be imported for AU45.
- Configured 18 LIWC study columns. Five fields remain provisional because the supplied Chapter Three enumerates only 13 categories; confirm all 18 against the original LIWC export/codebook.
- Added an 89-slot pseudonymous participant register and a 3,720-row blank frame-observation import template. The reported legacy counts (Truth/Lie/Uncertain) remain historical source labels and are not silently mapped to new motive targets; old records require re-adjudication.
- Preserved frame-level AU observations and added median aggregation to statement-level modelling features. The 3,720 frames are not treated as 3,720 independent statements.
- Added stable participant IDs to statement editing and made them mandatory for M2RF grouping.

### Multiclass benchmark and evaluation
- Added multiclass RBF-SVM, XGBoost, CatBoost and LightGBM comparators alongside the primary Random Forest.
- Added an sklearn-compatible CatBoost adapter to support GridSearchCV with CatBoost versions whose estimator tag API differs from the installed scikit-learn version.
- Added optional CPU installation via `INSTALL_BENCHMARK_MODELS_CPU.bat`.
- Added approximately 80:20 participant-grouped held-out testing and ten-fold participant-grouped inner CV, with strict feasibility checks and no row-wise fallback.
- Added comparison tables for accuracy, balanced accuracy, macro precision/recall/F1, weighted F1 and class-level results.

### Reliability and quality corrections
- Corrected motive-label reliability calculation to use the motive ontology rather than factual evidence-status labels.
- Added a separate motive-disagreement view.
- Made frame import validate participant, speaker, interview and statement mappings before writing.
- Tightened reviewer justification and two-valid-motive-reviewer gates for M2RF training. Intentional Lie and Uncertain cases now also require a separate motive-evidence source/reference at reviewer and final-adjudication stages.
- Added AU45 coding-source provenance and downloadable face-track sample files for manual/external AU45 coding.
- Aligned CLI and UI AU sample intervals to 0.05 seconds by default.

### Important limits
- The participant register and 3,720-observation import file are empty templates, not historical participant records or measurements.
- The supplied Chapter Three lists 13 LIWC categories; five configured fields remain provisional pending original LIWC source verification.
- EfficientNet-B0 remains an optional extended experiment and is excluded from the original 17-AU + 18-LIWC primary M2RF comparison.
- This build has not trained models on the original dataset; no accuracy or F1 findings are claimed.
- Random Forest natively supports multiclass classification. M2RF's application-specific contribution is the motive ontology, review/adjudication constraints, target validation, multimodal pipeline and grouped benchmark workflow—not a claim that vanilla Random Forest previously lacked multiclass capability.
