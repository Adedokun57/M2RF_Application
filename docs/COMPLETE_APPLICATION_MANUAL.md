# Complete Application Manual — Version 0.8.1

**Product:** Multimodal Statement Research Application (M2RF)  
**Edition:** Windows Local, CPU-first  
**Primary purpose:** Research classification of timestamped statements into exactly three motive-aware categories: **Truth**, **Intentional Lie**, and **Uncertain/non-deliberate falsehood**.

> **Scientific boundary:** This is an exploratory research application, not a lie detector. Facial and linguistic features do not establish truth, intention, credibility, guilt or deception. Do not use its outputs for policing, criminal investigation, employment, immigration, security screening, judicial or other consequential decisions.

## 1. The three primary M2RF classes

| Research class | Primary prediction | Definition |
|---|---|---|
| Truth | **Predicted Truth** | Factual statement independently supported by adequate evidence. |
| Intentional Lie | **Predicted Lie** | Factual statement independently shown to be false, with separate evidence supporting deliberate intent to mislead. |
| Uncertain / non-deliberate falsehood | **Predicted Uncertain** | Factual statement independently shown to be false, with evidence supporting a non-deliberate error such as a documented memory mistake or misunderstanding. |

`motive_unresolved` is an internal review status, not a fourth M2RF class. A false statement alone does not establish intentional deception. Absence of evidence of intent alone is not sufficient to assign Uncertain; positive evidence supporting a non-deliberate error is required. Unresolved cases are retained for audit and excluded from M2RF training.

## 2. What the application does

The application supports interview registration, statement segmentation, local audio transcription, speaker diarisation, within-video face/speaker candidate review, facial Action Unit extraction, licensed LIWC processing, optional EfficientNet-B0 visual feature extraction, research-data validation, independent reviewer assessment, inter-rater reliability, formal adjudication, five-algorithm multiclass benchmarking, statement-level prediction and research exports.

The primary M2RF experiment uses the original configured 17 FACS Action Units and 18 LIWC fields (35 fused input features). It compares Random Forest with multiclass RBF-SVM, XGBoost, CatBoost and LightGBM. EfficientNet-B0 is optional and is not part of the original 35-feature primary comparison.

## 3. Windows installation

1. Install 64-bit Python 3.11 (the package accepts Python 3.11–3.13).
2. Extract the ZIP package into a local folder such as `C:\Research\M2RF_App`.
3. Run `INSTALL_WINDOWS.bat` for the core application.
4. Run `INSTALL_VIDEO_CPU.bat` for Py-Feat/CPU facial analysis.
5. Run `INSTALL_BENCHMARK_MODELS_CPU.bat` for XGBoost, CatBoost and LightGBM.
6. Run `INSTALL_EFFICIENTNET_CPU.bat` only if using the optional visual embedding experiment.
7. Install FFmpeg and run `INSTALL_AUDIO_CPU.bat` if local transcription and diarisation are required.
8. Install and license LIWC separately.
9. Run `START_APPLICATION.bat`; the local dashboard normally opens at `http://127.0.0.1:8501`.

For a 16 GB RAM CPU-first computer, start with a short excerpt and the Whisper Base model. Large video processing and benchmark searches may be slow.

## 4. End-to-end research workflow

1. **Register authorised interviews.** Record source rights, institutional ethics status and permission for transcription and audiovisual processing.
2. **Register participants.** Use stable pseudonymous participant IDs. Keep names, consent forms and identity linkage keys outside the analysis project in protected institutional storage.
3. **Prepare transcripts.** Use faster-whisper where appropriate, check the transcript against the recording and retain the original ASR version for WER evaluation.
4. **Review speaker turns.** pyannote diarisation generates anonymous speaker labels; verify them manually. Face/voice candidate ranking is experimental and requires human confirmation.
5. **Segment atomic factual statements.** Each statement must have a statement ID, participant ID, speaker ID, interview/video ID and correct start/end timestamps.
6. **Import the original frame data.** Register the 89 actual pseudonymous participants and populate the 3,720-row frame template with real observations. These templates are blank and do not contain historical study data.
7. **Extract FACS features.** Use the configured 17-AU schema. AU45 may require human FACS or a validated external source; do not substitute another AU.
8. **Aggregate frame observations.** Preserve frame rows for traceability and aggregate AU measurements to the statement level before modelling. Frames are not 3,720 independent statements.
9. **Process LIWC.** Prepare statement transcripts, run the separately licensed LIWC product and import its CSV. The app has 18 configured fields; five remain provisional until checked against the original LIWC export/codebook.
10. **Validate the feature matrix.** Confirm participant, speaker, statement, timestamp and modality alignment. The primary model requires all 17 configured AU and 18 LIWC columns.
11. **Conduct independent assessment.** Reviewers separately assess factual accuracy and motive; facial/linguistic cues must not be used as evidence of intention.
12. **Calculate reliability.** Cohen's kappa is used for two reviewers; nominal Krippendorff's alpha for three or more reviewer profiles. Interpret coefficients alongside class prevalence, coverage and sample counts.
13. **Resolve disagreements.** An adjudicator records factual status and motive separately. Non-Truth motive labels require separate evidence supporting the motive or non-deliberate error.
14. **Train primary M2RF.** Only resolved, evidence-supported Truth, Intentional Lie and Uncertain cases explicitly selected for training are eligible. Motive unresolved is excluded.
15. **Evaluate the five classifiers.** Use the same eligible dataset, 35 primary features and participant partitions for Random Forest, SVM, XGBoost, CatBoost and LightGBM.
16. **Run predictions.** The prediction page lists only the primary M2RF Random Forest model. Only Predicted Truth, Predicted Lie and Predicted Uncertain are valid primary outputs.
17. **Export reports.** Download the primary M2RF report and three-class prediction history separately from optional supporting experiment records.

## 5. Dashboard tabs

### 5.1 Interview workspace

Register interviews, create timestamped statement records, extract AU features, prepare LIWC transcripts/imports, optionally extract EfficientNet embeddings and inspect the merged statement-level feature table. The primary feature matrix has 17 configured AUs plus 18 configured LIWC fields.

### 5.2 Audio & speaker analysis

Extract audio locally using FFmpeg, transcribe using faster-whisper, optionally diarise with pyannote and review anonymous voice turns. Face-to-speaker linking is a within-video heuristic, not face recognition or a validated active-speaker identity system.

### 5.3 Pilot validation

Check word error rate, approximate diarisation error, face/speaker candidate agreement, AU estimates against human references, LIWC provenance and per-statement feature coverage. These are pilot diagnostics and require independent reference data.

### 5.4 Dataset validation

Check required fields, IDs, participant assignments, timestamps, labels, feature joins, duplicates and missing measurements. Structural validation does not establish that evidence or labels are correct.

### 5.5 Model training & evaluation — primary M2RF

This tab foregrounds the primary M2RF experiment. It displays exactly three target classes and trains Random Forest plus four multiclass comparators on the 35-feature FACS+LIWC matrix. Reports show accuracy, balanced accuracy, macro precision/recall/F1, weighted F1, per-class results and confusion matrices. Binary and evidence-status Random Forest experiments are retained only inside the separate **Optional supporting experiments** expander. They answer different research questions and must not be reported as M2RF.

The evaluation uses participant-grouped approximately 80:20 held-out testing and ten-fold participant-grouped CV inside the training partition where the class-by-participant distribution supports it. The app stops if the split/folds are not feasible; it does not silently revert to row-wise splitting.

### 5.6 Primary M2RF prediction

The page first lists only the trained primary M2RF Random Forest bundle. A separate collapsed expander contains the four benchmark comparators (SVM, XGBoost, CatBoost and LightGBM), plus optional binary or evidence-status models. The app checks feature coverage before prediction. The only valid primary M2RF outputs are **Predicted Truth**, **Predicted Lie** and **Predicted Uncertain**. Low score separation creates a caution warning; it is not a fourth class and does not change the selected prediction.

### 5.7 Method & safeguards

Summarises the class definitions, evidence/motive separation, ethics and scientific limitations.

### 5.8 Factual evidence audit and research report

Displays factual evidence status counts (Truth, Falsehood, Indeterminate) for audit purposes. These are not the three primary M2RF prediction classes. The main statement report joins primary M2RF predictions only. Supporting model histories are available as a separate export.

### 5.9 Independent review & reliability

Stores independent factual and motive ratings, calculates agreement separately, records disagreements and supports final adjudication. Reviewer IDs are manually entered and are not authenticated accounts; the research team must enforce reviewer independence operationally.

### 5.10 Original M2RF study profile

Provides an 89-slot participant template and 3,720-row frame-observation template. They are import templates only. Populate them with actual authorised research records; do not treat blank slots as observations.

## 6. Primary M2RF prediction versus supporting experiments

| Task | Status in application | Classes / outputs |
|---|---|---|
| Primary M2RF | Main workflow and default prediction | Truth / Intentional Lie / Uncertain; Predicted Truth / Predicted Lie / Predicted Uncertain |
| Binary evidence-status baseline | Optional supporting experiment | Verified Truth / Verified Falsehood |
| Three-class evidence-status RF | Optional supporting experiment | Verified Truth / Verified Falsehood / Indeterminate |

The evidence-status model is not a motive model. It must not be mixed with primary M2RF metrics, confusion matrices or prediction reports.

## 7. Main data files

| File | Purpose |
|---|---|
| `data/metadata/participants.csv` | Pseudonymous participant register. |
| `data/metadata/videos.csv` | Interview/video metadata and rights/ethics declarations. |
| `data/metadata/statements.csv` | Statement records, factual labels, motive labels, adjudication and training eligibility. |
| `data/processed/frame_observations.csv` | Original frame-level AU observations. |
| `data/processed/au_features.csv` | Aggregated statement-level AU measurements. |
| `data/processed/liwc_features.csv` | Imported LIWC statement-level variables. |
| `data/processed/features.csv` | Merged statement-level feature table. |
| `data/processed/reviewer_annotations.csv` | Independent reviewer history. |
| `data/processed/adjudication_resolutions.csv` | Final factual/motive adjudication history. |
| `data/processed/model_predictions.csv` | Model predictions; primary M2RF rows identified by model type. |
| `results/evaluation_summary.json` | Saved M2RF and optional supporting model results. |
| `models/*.joblib` | Trained model pipelines and metadata. |

## 8. Research and technical limitations

- The 89 participants and 3,720 frame records are not populated in the ZIP; actual source data must be supplied.
- Chapter Three lists only 13 LIWC categories while the abstract says 18; verify the five provisional fields against the original export/codebook.
- Py-Feat may not provide AU45; use documented human or validated external coding and retain provenance.
- EfficientNet-B0 is an optional frozen full-frame embedding experiment, not the original primary input and not guaranteed face-only.
- Reviewer IDs are not authenticated and role-based permissions/blinding are not technically enforced.
- A successful software run does not validate data rights, consent, evidence quality, class validity or scientific conclusions.
- The Random Forest uses standard scikit-learn tree construction. The application-specific contribution is its motive ontology, independent evidence/motive adjudication, target eligibility, multimodal processing and grouped evaluation—not a claim that ordinary Random Forest cannot classify multiple classes.
- No model accuracy results are preloaded or claimed. Synthetic tests check software behaviour only.

## 9. Troubleshooting and safe operation

- If the app cannot find features, complete AU extraction and LIWC import, then merge/validate the feature table.
- If model training stops, inspect the returned class-by-participant counts and confirm that each class has enough distinct participants for the required grouped folds.
- If a benchmark algorithm is unavailable, run `INSTALL_BENCHMARK_MODELS_CPU.bat` in the core environment.
- If a prediction is blocked, inspect feature coverage; do not replace missing features with zero.
- If a model is invalidated after data changes, retrain it before prediction.
- Back up the complete project folder securely. The application does not encrypt local research files or provide account-based access control.
