# M2RF Research Protocol and Dataset Specification — v0.8.1

## 1. Research target and terminology

The primary research contribution is the **Motive-Driven Multiclass Random Forest (M2RF)** experiment. Its supervised target is:

| Internal label | Model output | Operational definition |
|---|---|---|
| `truth` | Predicted Truth | Atomic factual claim supported by sufficient independent evidence. |
| `intentional_lie` | Predicted Lie | Factual claim independently established as false, with separate and credible contextual evidence supporting deliberate intent to mislead. |
| `uncertain_unintentional_falsehood` | Predicted Uncertain | Factual claim independently established as false, with separate evidence supporting a non-deliberate error, such as a supported memory lapse, misunderstanding or miscommunication. |

`motive_unresolved` is not one of the three supervised target classes. It means the available research material does not establish intention and must be retained as unresolved/excluded rather than assigned to Intentional Lie or Uncertain for convenience.

The application maintains a separate factual evidence dimension:

- `verified_truth`
- `verified_falsehood`
- `indeterminate` (evidence is insufficient, conflicting or inconclusive)

The ontology links the two dimensions: `truth` requires `verified_truth`; `intentional_lie` and `uncertain_unintentional_falsehood` require `verified_falsehood`. `indeterminate` evidence status is not the same as the M2RF `uncertain_unintentional_falsehood` class. This distinction must be maintained in the thesis, labels and results.

Factual falsity does not prove intent. Facial Action Units, visual embeddings, LIWC variables, nervousness, denial or a later conviction must not by themselves be used to assign motive. Intentional Lie and Uncertain require independent contextual evidence and a written reviewer/adjudicator rationale. The model predicts these research labels from measured features; it does not independently observe or prove intention.

## 2. Unit of observation and 89-participant / 3,720-row reconciliation

The supplied thesis describes 89 participants and 3,720 image/frame instances. The v0.8.0 application preserves both levels:

1. **Frame-observation level:** each sampled video frame with a single usable visible face, participant ID, speaker ID, interview/video ID, statement ID, frame index, time and 17 AU measurements. The import template has 3,720 placeholder rows.
2. **Statement-modelling level:** one atomic, timestamped factual statement. Multiple frame-level AU observations linked to a statement are aggregated by the median for each AU. The corresponding 18 LIWC values are attached once to that statement. The 35-feature fused vector is then used for the primary experiment.

Frame rows are repeated measurements nested within statements and participants; they are not independent people or independent test examples. The model splits and groups by stable `participant_id`, ensuring that every statement and frame-derived statement feature for a participant remains on one side of the test boundary.

The application creates an 89-slot pseudonymous participant register and a 3,720-row blank frame-observation template. These are **not** the original historic data. The researcher must populate them from authorised original data. The app never generates participant identities, frame measurements, labels or original class values. The reported historic class totals (Truth 1,500; Lie 1,440; Uncertain 780) are shown only as original source-label reference counts. They are not pre-mapped to the revised motive-aware targets. Every legacy Lie/Uncertain record must be re-adjudicated using the new motive evidence requirements before it can enter M2RF training.

## 3. Original FACS and LIWC schema

### 3.1 FACS features

The original 17-AU schema is:

`AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15, AU20, AU23, AU24, AU25, AU26, AU45`.

The installed Py-Feat Detectorv2 must return each selected output. If AU24 or AU45 is absent in the installed detector/version, extraction must stop with a diagnostic; values must not be fabricated or replaced with a different AU. Record detector version, model weight version, extraction settings, frame sampling interval, valid-frame counts and human face/speaker review.

The current frame sampling default is 0.05 seconds (20 sampling points per second), subject to source frame rate, timestamp decoding and successful detection. This is a sampling target, not a guarantee of 20 unique valid faces per second.

### 3.2 LIWC features

The application configures 18 columns:

`first_person_pronoun, third_person_pronoun, negate, posemo, negemo, anx, anger, sad, cogproc, tentat, certain, social, differ, insight, cause, discrep, family, friend`.

The supplied Chapter Three explicitly lists 13 categories while the abstract reports 18. The final five columns (`insight, cause, discrepancy, family, friends`) are provisional candidates. Verify all 18 names and mappings against the historic LIWC-22 export or feature-selection codebook before describing the app as an exact reproduction. Manual column mapping in the app must identify the corresponding licensed LIWC output columns. The app does not contain LIWC dictionaries or calculate LIWC scores itself.

## 4. Independent annotation and adjudication

Each statement receives independent assessments of factual evidence status and motive. At least two distinct reviewer profiles are required. The latest independent rating per reviewer/statement is used for agreement calculations, while all submissions are retained in an append-only history.

For Intentional Lie and Uncertain/non-deliberate falsehood, reviewers must provide a separate written motive justification supported by independent context. If the evidence does not establish intention or non-deliberate error, select `motive_unresolved` and exclude the case from M2RF training.

Calculate Cohen's kappa for two reviewers and nominal Krippendorff's alpha for three or more reviewers. Report coefficient, exact agreement, number of statements, reviewer coverage, class prevalence and disagreement counts. Reliability coefficients do not prove that the labels are correct. Reviewers must not see one another's ratings before submitting; the app's local reviewer IDs are not authentication and cannot enforce blinding or permissions.

An adjudicator retains the separate final factual evidence label and final motive class. M2RF inclusion requires: resolved factual status; resolved motive class; at least two valid motive ratings; adjudicator ID; method; timestamp; evidence ID; reasoned motive rationale; and explicit inclusion flag. Unknown motive and unresolved cases are excluded.

## 5. Primary M2RF model and algorithm comparison

The primary feature set is the original mid-level concatenation of 17 FACS AUs and 18 LIWC values (35 columns). EfficientNet-B0 remains an optional extension/ablation and is not included in the original bimodal primary five-algorithm comparison.

The five compared multiclass algorithms are:

1. Random Forest — primary M2RF candidate.
2. RBF Support Vector Machine.
3. XGBoost.
4. CatBoost.
5. LightGBM.

The application uses a shared participant-grouped outer test partition for all available algorithms. A stratified group five-fold split provides an approximately 80:20 held-out participant fold. Ten-fold stratified participant-grouped cross-validation is used within the training participants for grid search, where each fold contains all three classes. If there are fewer than ten distinct training participants per class or the grouping cannot place all classes in every fold, the application stops and reports infeasibility; it does not silently revert to row-wise CV.

Numeric imputation is fitted inside the pipeline and therefore only on each training fold. Scaling is applied to SVM within the pipeline; tree-based models do not require standardisation. Hyperparameter search is scored using macro F1. The same test partition and class order are used for each available algorithm.

Report accuracy, balanced accuracy, macro precision, macro recall, macro F1, weighted F1, per-class precision/recall/F1, test support and the fixed-order confusion matrix. Do not enter or infer performance values until the actual research dataset has been trained and held-out tested.

## 6. Naming and novelty statement

“Motive-Driven Multiclass Random Forest (M2RF)” describes the primary Random Forest experiment because its three target classes are defined through independently adjudicated motive categories. Standard scikit-learn Random Forest supports multiclass classification natively. The current application-specific contribution is the motive/evidence ontology, annotation controls, adjudication eligibility, class encoding, participant-grouped tuning and comparative evaluation. Do not claim that an ordinary Random Forest algorithm has been mathematically extended solely by adding a third target class. Any novel tree-level, loss, weighting or decision mechanism must be specified separately, implemented and validated through ablation experiments before claiming algorithmic novelty.

## 7. Limitations and ethics

The application is a research prototype, not a lie detector or forensic decision tool. It must not be used to accuse, exonerate, screen, rank or make consequential decisions about individuals. Do not infer intention from facial or linguistic patterns. Verify platform terms, copyright/source rights, ethics approval, data protection obligations and the separate LIWC/Py-Feat model licences. Store direct identifiers and linkage keys separately under appropriate institutional security controls.

The local app uses manual reviewer profiles rather than authenticated accounts. Blind review, identity verification, role-based access and secure custody remain the research team's responsibility. External validation, repeated/nested evaluation, cluster-aware confidence intervals, calibration, formal statistical comparisons and demographic/source subgroup analysis remain additional thesis-analysis requirements.
