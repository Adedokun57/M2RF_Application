> **v0.8.1 interface/reporting update:** The application now foregrounds the primary M2RF task and its only three prediction outputs — Predicted Truth, Predicted Lie and Predicted Uncertain. Supporting binary and factual evidence-status models remain available separately and must not be combined with primary M2RF reports. See `PRIMARY_M2RF_WORKFLOW_v0.8.1.md` and `RELEASE_NOTES_v0.8.1.md`.

# M2RF v0.8.0 — Implementation Alignment Guide

## 1. Intended research contribution and target classes

The primary experiment is a **Motive-Driven Multiclass Random Forest (M2RF)** research model. Its target is a separately adjudicated motive category, not simply the factual accuracy status of a statement.

| M2RF target | Required model output | Minimum target definition |
|---|---|---|
| Truth | Predicted Truth | The atomic factual claim is independently verified as true. |
| Intentional Lie | Predicted Lie | The claim is independently verified as false, and separate contextual evidence supports deliberate intent to mislead. |
| Uncertain / non-deliberate falsehood | Predicted Uncertain | The claim is independently verified as false, and separate contextual evidence supports a non-deliberate error (such as a documented memory error or a correction supported by contemporaneous records). |

`motive_unresolved` is a separate review state, not a fourth M2RF class. It remains available as an annotation outcome and is included when measuring reviewer agreement about motive assessment, but it is excluded from the M2RF supervised training set. A false factual statement for which intention cannot be established remains motive-unresolved. Lack of evidence of intent alone does not establish an unintentional error.

The factual evidence label remains stored independently:

- `verified_truth` can align with the M2RF `truth` target.
- `verified_falsehood` can align with `intentional_lie` or `uncertain_unintentional_falsehood`, provided the motive evidence supports that conclusion.
- `indeterminate` / unverifiable evidence is not sufficient to assign any of the three motive targets and must not be forced into the Uncertain class.

Facial Action Units, EfficientNet visual embeddings and LIWC features are predictors. They must never be used as evidence that a person intended to deceive. A facial movement, nervousness, denial or subsequent conviction is not, by itself, motive evidence.

For every reviewer who selects Intentional Lie or Uncertain/non-deliberate falsehood, the app requires a written motive justification and a **separate motive-evidence source/reference**. The adjudicator must record a final motive-evidence reference before such a case can enter M2RF training. This reference must support the intent/error assessment, not merely repeat the record that establishes factual falsity. Truth cases rely on their independent factual evidence record.

## 2. Name and novelty: what M2RF means in this implementation

The name **Motive-Driven Multiclass Random Forest (M2RF)** accurately describes this experiment as a Random Forest trained to predict three independently adjudicated motive-related research categories.

The underlying Random Forest tree-building algorithm remains the standard scikit-learn RandomForestClassifier. Random Forest already supports multiclass classification natively. The `MotiveDrivenRandomForestClassifier` adapter constrains the allowed target ontology, verifies that all three classes are present in a fit, and exposes the research-specific output labels. It does not introduce a new tree-splitting or ensemble-learning algorithm.

Accordingly, the application-specific contribution is the integrated research framework: the motive ontology, independent factual and motive assessments, adjudication eligibility gates, multimodal feature preparation, target validation, grouped model selection and five-algorithm comparative evaluation. A stronger claim of a novel Random Forest algorithm would require a separately specified mathematical/model-level modification and controlled ablation experiments.

## 3. Original sample profile: 89 participants and 3,720 frame observations

The supplied thesis methodology reports 89 participants and 3,720 image/frame instances. The application provides:

- an 89-slot pseudonymous participant register;
- a 3,720-row frame-observation import template;
- strict validation of participant, speaker, interview, video, statement and frame identifiers;
- preservation of frame-level AU rows; and
- aggregation of the frame-level AU observations to one median AU vector per timestamped statement for primary modelling.

The templates are blank placeholders. They do not contain the original participants, source videos, measured AU values, LIWC scores or labels. The researcher must import and verify the actual authorised study records. The historic class counts (Truth 1,500; Lie 1,440; Uncertain 780) are displayed only as source-reported legacy-label references. They are not automatically converted to Intentional Lie or Uncertain/non-deliberate falsehood; every legacy record must be re-adjudicated under the motive evidence rules before M2RF training.

The 3,720 frame instances are not 3,720 independent statements or participants. The primary M2RF modelling matrix contains one row per statement, created by aggregating the linked frames. This reduces frame-level pseudo-replication and keeps the model target at the factual-statement level. It is a deliberate statement-level modelling choice and is not a literal frame-level replication of the historic experiment.

## 4. The original 17 facial Action Units

The configured AU schema is the list in the supplied Chapter Three:

`AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15, AU20, AU23, AU24, AU25, AU26, AU45`.

The current Py-Feat Detectorv2 documented output uses a 20-AU set that does not include AU45 (blink). The app therefore extracts the available thesis AUs and leaves AU45 missing with an explicit coding-source marker when the installed detector does not emit it. AU45 must then be supplied by independent human FACS coding or a separately validated external detector. The application must not replace AU45 with AU17, AU43 or another AU.

When using the face-track workflow, the researcher can download `face_track_samples.csv`, add AU45 values and a non-empty `AU45_coding_source`, and upload the revised file. Values must use a scale compatible with the other AU features (the current numeric validation expects 0–1). If AU45 is missing for all observations, the primary 17-AU M2RF training matrix is incomplete and training stops.

The automated Py-Feat measurements are estimates, not expert FACS coding. Their correspondence with human reference coding should be examined in the pilot.

## 5. The 18 LIWC fields and source discrepancy

The application configures 18 canonical study columns. The supplied Chapter Three explicitly names only 13 categories, while the abstract states that 18 linguistic features were used. The 13 explicitly named categories are:

1. First-person pronoun
2. Third-person pronoun
3. Negation
4. Positive emotion
5. Negative emotion
6. Anxiety
7. Anger
8. Sadness
9. Cognitive process
10. Tentativeness
11. Certainty
12. Social processes
13. Differentiation

Five additional configured candidates are currently provisional: `insight`, `cause`, `discrep`, `family` and `friend`. They must be checked against the original LIWC-22 export, feature-selection record or codebook before the researcher claims exact reproduction of the historical 18 variables. The importer requires all 18 mapped columns and preserves the values from the separately licensed LIWC export. It does not generate LIWC scores or verify the licence.

## 6. Mid-level fusion and modelling unit

The primary thesis-aligned feature matrix contains 35 configured columns:

- 17 AU columns; and
- 18 LIWC columns.

Frame-level AU measurements are aggregated by statement using the median, then joined one-to-one with the LIWC scores for that statement. The result is one observation per statement. EfficientNet-B0 is retained as an optional extension experiment, but it is excluded from the primary original FACS(17)+LIWC(18) comparison. The current EfficientNet implementation uses sampled visual frames and is not guaranteed to receive verified face-only crops.

## 7. Five-algorithm multiclass benchmark

The primary 35-feature fused M2RF experiment compares:

1. Random Forest (primary M2RF classifier)
2. RBF Support Vector Machine
3. XGBoost
4. CatBoost
5. LightGBM

The four non-RF algorithms are comparators, not components of the Random Forest. They share the same target classes, 35 input features, participant partitions and metric definitions. Optional CPU packages are installed by running `INSTALL_BENCHMARK_MODELS_CPU.bat` after the core application has been installed. CatBoost is wrapped in a small scikit-learn-compatible adapter so its native multiclass learner can be used with the app's GridSearchCV workflow across differing scikit-learn estimator-tag APIs.

## 8. Participant-grouped evaluation

The outer partition uses five-fold StratifiedGroupKFold and reserves one fold as an approximately 20% participant holdout (approximately 80% of participants remain for training). All statements from a participant remain together. The actual statement count ratio may differ from 80:20 because participants can contribute different numbers of statements.

Inside the training participants, the model uses ten-fold StratifiedGroupKFold for hyperparameter search, with macro F1 as the selection score. The pipeline fits median imputation (and SVM scaling) within each training fold. The application checks that every fold contains all three classes in both the training and validation partitions and that participants do not cross folds. If ten valid folds cannot be constructed, the run stops with a diagnostic. It does not silently fall back to row-wise cross-validation.

The held-out participant results are reported using accuracy, balanced accuracy, macro precision, macro recall, macro F1, weighted F1, per-class precision/recall/F1, and a confusion matrix with fixed class ordering. The application does not yet provide repeated nested CV, external validation, cluster-aware confidence intervals or calibrated probability estimates.

## 9. What the application has not reproduced or supplied

The v0.8.0 package contains software logic, templates and a research workflow. It does not include the historic source videos, 89 real participant mappings, 3,720 measured frame records, original 18-column LIWC output, independent motive evidence or historic experiment results. Synthetic pipeline tests verify software behaviour only. They do not reproduce the research experiment or establish accuracy. No accuracy or F1 result is pre-populated or claimed.
