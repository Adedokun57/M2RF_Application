M2RF Research Application — v0.8.2

**Institutional interface redesign:** Inter typography, consistent research-workspace styling, and selectable Light/Dark appearance. This is a presentation-layer update; the existing research workflows and model logic are retained. See `docs/RELEASE\\\\\\\_NOTES\\\\\\\_v0.8.2.md`.

Motive-Driven Multimodal Statement Research Application (M2RF)

**Version 0.8.2 — Windows Local Edition, CPU-first**

This research application has one clearly identified primary task: a motive-aware three-class M2RF classification experiment using statement-level facial Action Units and linguistic features. Its only primary classes are **Truth**, **Intentional Lie**, and **Uncertain/non-deliberate falsehood**, with corresponding outputs **Predicted Truth**, **Predicted Lie**, and **Predicted Uncertain**. Factual evidence review and motive adjudication are separate internal research processes; `motive\\\\\\\_unresolved` is an audit status, not a fourth class. The primary M2RF experiment fuses the original 17 configured FACS Action Units and 18 configured LIWC fields, then compares Random Forest with multiclass SVM, XGBoost, CatBoost and LightGBM using participant-grouped evaluation. Binary and factual evidence-status models remain optional supporting experiments.

> \\\\\\\*\\\\\\\*Scientific boundary:\\\\\\\*\\\\\\\* This is not certified a lie detector. It has to be certified for policing, criminal investigation, employment, immigration, discipline, security, judicial or other consequential decisions. For now, results are exploratory research associations only.

1\. What is new in v0.8.2

* Local automatic speech recognition (ASR) using faster-whisper, including word/segment timestamps and an editable review transcript.
* Local speaker diarisation using pyannote.audio Community-1, producing anonymous interview-scoped speaker IDs.
* Word-to-speaker attribution by temporal overlap, with explicit `UNASSIGNED` and `AMBIGUOUS` outcomes.
* Experimental within-video face-track/speaker candidate ranking from AU25/AU26 mouth/jaw dynamics. Candidates require human confirmation; this is not biometric face recognition or a validated active-speaker recognition network.
* Pilot diagnostics for transcript word error rate (WER), approximate diarisation error rate (DER), candidate face-track agreement, AU comparison against independent human reference scores, transcript-hash provenance and per-statement feature coverage.
* Time-window checks so video face/speaker matching only uses the actual diarisation/audio excerpt interval.
* LIWC transcript hashes are maintained per statement, including partial-batch imports. Unkeyed replacement imports invalidate old hashes for the affected statements rather than preserving misleading provenance.

2\. Install and run on Windows

1. Install Python 3.11 64-bit (Python 3.12 or 3.13 are also accepted by the package dependency range).
2. Extract the project into a local folder, e.g. `C:\\\\\\\\Research\\\\\\\\Multimodal\\\\\\\_Statement\\\\\\\_Research\\\\\\\_App`.
3. Run `INSTALL\\\\\\\_WINDOWS.bat` for the core dashboard and research libraries.
4. Run `INSTALL\\\\\\\_VIDEO\\\\\\\_CPU.bat` for CPU PyTorch/Py-Feat facial analysis; check the relevant package and model-weight licence terms.
5. Install FFmpeg for Windows and ensure `ffmpeg.exe` is on PATH.
6. Run `INSTALL\\\\\\\_AUDIO\\\\\\\_CPU.bat` to create the separate `.audio\\\\\\\_venv` with CPU PyTorch, faster-whisper and pyannote.audio.
7. Run `START\\\\\\\_APPLICATION.bat`. The dashboard opens at `http://127.0.0.1:8501`.

The separate audio environment isolates PyTorch/pyannote dependencies from the core application and Py-Feat environment. On a 16 GB RAM computer, start with the Whisper `base` model and 1–2 minute pilot excerpts. CPU processing may be slow. Initial model downloads require Internet access; subsequent inference can run locally after files are cached.

3\. End-to-end interview workflow

1. **Register an interview:** upload a local video or register a local file path. Record source-rights status, institutional ethics status and specific authorisation for audio, video, transcription, diarisation and audiovisual analysis.
2. **Generate transcript and diarisation:** from **Audio \& Speaker Analysis**, choose an ASR model/language. For diarisation, accept the pyannote model conditions and provide a Hugging Face read token for that run. The token is not persisted by the app. Use transcription-only if diarisation is not authorised or not needed.
3. **Review speech turns:** correct transcript words and boundaries. Review anonymous voice labels. ASR turns are not automatically atomic factual statements.
4. **Create statement segments:** import selected reviewed speech turns as pending draft statements, then edit and split compound text into atomic factual claims as required. Assign approved project pseudonymous speaker IDs after human review.
5. **Associate visible face tracks:** run the experimental within-video candidate ranking over the audio-processed interval. Inspect contact sheets and candidate pairs. Confirm/reject each proposed face/voice link manually. No cross-video face identity matching is performed.
6. **Extract AUs:** use only manually confirmed face/speaker tracks. The Py-Feat pipeline rejects no-face placeholders, multiple-face frames and incomplete configured AU vectors; it records sampled/valid frame counts and quality status.
7. **Process LIWC:** prepare transcript inputs and use the licensed LIWC-22 CLI directly from the app if your licence permits and the CLI/service is installed. Otherwise use the licensed GUI and import its export. Transcript hashes are checked on import and in pilot reporting.
8. **Inspect and validate:** inspect modality coverage, timestamp bounds, speaker alignment, extraction audit and LIWC provenance. Use the Pilot Validation tab to compare automated outputs with independently created references.
9. **Independent evidence and motive annotation:** reviewers separately record factual status and motive assessment. Truth must align with verified truth. Intentional Lie and Uncertain/non-deliberate falsehood require verified falsity plus independent, documented evidence supporting the respective motive. Unknown motive is retained separately and excluded from M2RF fitting.
10. **Adjudicate:** at least two reviewers provide ratings, with written motive justifications for non-truth classes. An adjudicator records the final factual status and motive class. Reliability is calculated separately for factual and motive ratings.
11. **Prepare the original study data:** register 89 pseudonymous participants and import 3,720 frame-level AU observations. The frame template is blank; populate it from actual source data. Aggregate AU values to timestamped statement-level medians before modelling. LIWC remains statement-level.
12. **Train/evaluate:** install XGBoost, CatBoost and LightGBM with `INSTALL\\\\\\\_BENCHMARK\\\\\\\_MODELS\\\\\\\_CPU.bat`. Train the primary M2RF Random Forest and the four multiclass comparators on the original 17-AU + 18-LIWC fused feature set. The outer split uses participant-grouped approximately 80:20 holdout; ten-fold grouped CV is used for inner tuning where the participant distribution supports it.
13. **Explore prediction:** the prediction tab defaults to the primary M2RF Random Forest model only. Its only outputs are Predicted Truth, Predicted Lie and Predicted Uncertain. The four benchmark comparators and supporting binary/evidence-status models are available in a separate optional expander and are never presented as the primary M2RF Random Forest output. Scores are uncalibrated and have no operational use.

Read `docs/END\\\\\\\_TO\\\\\\\_END\\\\\\\_INTERVIEW\\\\\\\_WORKFLOW.md` before starting the pilot.

4\. LIWC-22 direct execution

The application can invoke the official `LIWC-22-cli` in `wc` mode using the user's separately installed product. It does not package LIWC code or dictionaries. The official CLI is documented as an academic-license companion; the vendor requires the LIWC-22 desktop application or licence-validation application to be active before calling it. Academic licences are stated to be for purely academic university research and exclude some research carried out for, on behalf of, or in conjunction with other entities. Confirm in writing that the licence covers the specific University of Ibadan/NISER project before use. If not, use the appropriate authorised licence or a permitted alternative dictionary/product. See `docs/LIWC22\\\\\\\_CLI\\\\\\\_INTEGRATION.md`.

5\. Face-to-speaker association: precise limitation

The application automatically ranks candidate links between anonymous diarised voices and temporary face tracks inside a single video by comparing speech activity with temporal AU25/AU26 mouth/jaw movement. The association score is a correlation-like ranking statistic, not a calibrated probability. It is not a pretrained active-speaker recognition model and it does not establish a person's identity. Human visual review is mandatory. Off-screen, overlapped, ambiguous or cutaway segments should remain unassigned when the evidence does not support a unique correspondence. See `docs/AV\\\\\\\_FACE\\\\\\\_SPEAKER\\\\\\\_LINKAGE.md`.

6\. Pilot validation

The Pilot Validation tab produces statement-level diagnostics and supports independent reference uploads:

* manually corrected transcript CSV (`statement\\\\\\\_id, reference\\\\\\\_transcript`) for WER;
* manually annotated diarisation turns (`start\\\\\\\_seconds, end\\\\\\\_seconds, speaker\\\\\\\_id`) for approximate DER;
* independently labelled face/voice pairs (`speaker\\\\\\\_id, reference\\\\\\\_face\\\\\\\_track\\\\\\\_id`), with `OFF\\\\\\\_SCREEN`, `NO\\\\\\\_VISIBLE\\\\\\\_FACE` or `AMBIGUOUS` for unscoreable cases;
* independently human-coded statement-level AU reference CSV (`statement\\\\\\\_id, speaker\\\\\\\_id, AU01, ...`) for association analysis and, only when the scales truly match, MAE/RMSE;
* a per-statement human QC checklist for transcript, boundaries, diarisation, face linkage, AU alignment and LIWC alignment.

The built-in DER is only an approximate grid-based diagnostic and excludes overlapped speech. The AU comparison is a pilot diagnostic, not FACS certification. Pre-specify acceptance thresholds before inspecting results. The app's unit tests use synthetic or mocked data; they do not establish real-world ASR, diarisation, face-link or AU validity. See `docs/PILOT\\\\\\\_VALIDATION\\\\\\\_PROTOCOL.md`.

7\. Main files and local data

* `app.py` — Streamlit dashboard and orchestration.
* `cli.py` — command-line project, feature and model operations.
* `src/audio\\\\\\\_pipeline.py` — audio clearance, anonymous speaker mapping, word attribution and ASR draft statement generation.
* `scripts/audio\\\\\\\_worker.py` — isolated local FFmpeg/faster-whisper/pyannote worker.
* `src/av\\\\\\\_speaker\\\\\\\_matching.py` — face-track extraction and experimental within-video candidate association.
* `src/video\\\\\\\_features.py` — statement-level Py-Feat AU extraction and frame-quality gates.
* `src/liwc\\\\\\\_cli.py` — safe subprocess adapter to official LIWC-22 CLI.
* `src/liwc\\\\\\\_integration.py` — LIWC transcript export, key mapping, strict import and provenance helpers.
* `src/pilot\\\\\\\_validation.py` — statement-level alignment reports and reference comparisons.
* `src/modeling.py` — binary/evidence-status training and motive-driven five-algorithm M2RF benchmarking with participant-grouped evaluation.
* `config/settings.json` — original 17-AU and 18-field LIWC schema, motive labels and coverage thresholds.
* `config/study\\\\\\\_profile.json` — reported target of 89 participants and 3,720 frame observations.
* `data/templates/participants\\\\\\\_89\\\\\\\_template.csv` — blank pseudonymous participant register template.
* `data/templates/frame\\\\\\\_observations\\\\\\\_3720\\\\\\\_template.csv` — blank 3,720-row original-study frame observation template.
* `src/study\\\\\\\_profile.py` — frame-level validation and aggregation to statement-level modelling records.
* `data/metadata/videos.csv`, `data/metadata/statements.csv` — project manifests.
* `data/raw\\\\\\\_videos/` — local research video copies.
* `data/processed/audio/<interview\\\\\\\_id>/` — ASR, diarisation and transcript review files.
* `data/processed/audiovisual/<interview\\\\\\\_id>/` — face-track samples, contact sheet, candidates and human review.
* `data/processed/liwc\\\\\\\_cli/<interview\\\\\\\_id>/` — LIWC CLI inputs, outputs, logs and run metadata.
* `data/processed/liwc\\\\\\\_provenance/<interview\\\\\\\_id>.csv` — statement transcript hashes.
* `data/processed/au\\\\\\\_features.csv`, `liwc\\\\\\\_features.csv`, `features.csv` — modality feature sources and merged table.
* `data/processed/pilot\\\\\\\_validation/<interview\\\\\\\_id>/` — human validation checklist.
* `models/`, `results/`, `logs/` — trained models, evaluation outputs and diagnostics.

8\. Evidence status and analysis rules

* `verified\\\\\\\_truth`: reliable independent evidence supports the factual claim.
* `verified\\\\\\\_falsehood`: reliable independent evidence contradicts the claim; this does not establish intent to deceive.
* `indeterminate`: evidence is insufficient or conflicting. It is retained for documentation/analysis planning but excluded from current binary supervised training.

A speech turn is not automatically a claim. Review and segment compound statements into atomic factual propositions where the evidence scope requires it. Use independent annotators and an adjudication process defined in the research protocol.

9\. Security and data governance

This is a localhost application, not an authenticated multi-user system. It has no in-app role-based access management or complete tamper-evident audit trail. Restrict the Windows account and project folder, use approved encrypted storage/backups, and keep direct identifiers, consent forms and linkage keys separately. The app's rights/ethics fields are researcher declarations and gates; the software does not verify approvals or source licences. Process only within approved consent/ethics scope. Do not expose the dashboard to a network by changing its bind address without a full security review.

The Hugging Face token is passed to the local audio worker as a process environment value and is not written to project files; avoid sharing screenshots/logs containing credentials. Model weights are downloaded/cached on first use. Follow pyannote model access conditions and attribution/licence terms.

10\. Build verification and outstanding requirements

Version 0.4.0 automated tests and Python compilation pass in the build environment. Tests cover excerpt timestamp offsets, word/speaker overlap, no-face AU detector results, face candidate interval clipping, pilot reference comparisons, LIWC statement hashes and partial-batch provenance merging. They do not run real Py-Feat, faster-whisper, pyannote or the LIWC-22 CLI against the user's research recordings. The Windows installer and full Streamlit interface must still be run on the target computer.

Before thesis-grade analysis, complete an approved pilot with independent transcript, diarisation, face/voice and human FACS reference annotations; calculate annotation reliability; predefine acceptance criteria; quantify failure and abstention; validate language/accent performance; complete source-aware subject-independent model evaluation; and obtain uncertainty estimates/statistical comparisons. No research accuracy result is preloaded or claimed.



v0.5.0 — Optional EfficientNet-B0 visual embeddings

The application now includes an optional, CPU-first EfficientNet-B0 feature extraction workflow. Install its dependencies with `INSTALL\\\\\\\_EFFICIENTNET\\\\\\\_CPU.bat`. For each statement, the application samples up to 24 frames and aggregates frozen ImageNet EfficientNet-B0 embeddings into 1,280 mean and 1,280 standard-deviation features. The resulting statement-level file is `data/processed/efficientnet\\\\\\\_features.csv`; the merged `features.csv` includes these columns.

Training variants now include EfficientNet-only, AU+EfficientNet, LIWC+EfficientNet, and AU+LIWC+EfficientNet, in addition to the existing AU-only, LIWC-only and AU+LIWC variants. All model evaluation continues to group by speaker. Missing modality values are left missing and handled inside the training pipeline; they are not zero-filled.

**Important limitation:** this first release samples full video frames; it does not guarantee face crops or active-speaker identification. EfficientNet embeddings can therefore encode scene, background, camera and other visual context as well as visible people. Treat them as exploratory visual features, not facial measurements. Face/speaker correspondence must be reviewed separately. The backbone is frozen; fine-tuning is not implemented.



v0.6.0 — Three-status evidence adjudication

* Explicit evidence statuses: `verified\\\\\\\_truth` (T), `verified\\\\\\\_falsehood` (F), and `indeterminate` (I).
* Evidence adjudication workspace records evidence ID, evidence source, justification, reviewer decision, reviewer ID and UTC adjudication timestamp.
* Interview workspace displays status counts and statement-level status labels.
* Indeterminate statements remain in the dataset but are excluded from binary truth/falsehood supervised training.
* Model predictions are written to `data/processed/model\\\\\\\_predictions.csv`, separate from evidence labels. Low model-score separation can produce an abstention outcome.
* CSV and JSON exports provide evidence-status summaries and statement-level reports, with the latest model output kept in separate fields.
* Changing adjudication invalidates trained model bundles; retraining is required.

**Interpretive safeguard:** `verified\\\\\\\_falsehood` means the factual claim is contradicted by sufficient independent evidence. It does not establish that the speaker knowingly lied. Model outputs are exploratory associations, not proof of truth, deception or intent.



v0.7.0 — Independent reviewer adjudication and evidence-status three-class Random Forest

Independent annotation and reliability

* Independent ratings are appended to `data/processed/reviewer\\\\\\\_annotations.csv`; repeat submissions create new history rows rather than overwriting earlier judgments.
* The latest rating per reviewer and statement is used for reliability calculations, while all submissions remain exportable.
* With exactly two reviewer profiles, the application calculates Cohen's kappa on statements rated by both reviewers.
* With three or more reviewer profiles, the application calculates Krippendorff's alpha using nominal distance and supports missing reviewer ratings.
* Exact percentage agreement and rating coverage are reported alongside the chance-corrected coefficient.
* Reliability is calculated before formal disagreement resolution. The application does not apply universal acceptability thresholds; interpretation must consider sample size, class prevalence and the research protocol.

Formal disagreement resolution

* At least two distinct reviewer profiles must rate a statement before the resolution form becomes available.
* The adjudicator records the final evidence label, resolution method, adjudicator ID, rationale, evidence ID and source.
* Original independent ratings are preserved in the reviewer history; resolution decisions are appended separately to `data/processed/adjudication\\\\\\\_resolutions.csv`.
* Unresolved cases remain non-adjudicated and are excluded from both model training tracks.
* A resolved Indeterminate statement can be selected for the three-class track but cannot enter binary Truth/Falsehood training.

Separate modelling tracks

1. **Binary models:** Truth and Falsehood only, using the existing model comparison and feature variants.
2. **Three-class Random Forest:** an independent `RandomForestClassifier` predicts exactly one of `Predicted Truth`, `Predicted Falsehood`, or `Predicted Indeterminate`. Training requires records with `final\\\\\\\_adjudication\\\\\\\_status=resolved` and explicit `include\\\\\\\_for\\\\\\\_multiclass\\\\\\\_training=true`.

The three-class target is the adjudicated evidence status. Indeterminate is not a psychological state and is not equivalent to a low-confidence prediction. The model stores its predicted class separately from the research evidence label. Low score separation is an additional review warning; it does not rewrite a predicted class as Indeterminate.

Evaluation and safeguards

* Both modelling tracks use speaker-grouped train/test partitions and grouped cross-validation; preprocessing is fitted inside training folds.
* The multiclass evaluation includes balanced accuracy, macro/weighted F1, class-level precision/recall, a fixed-order confusion matrix and per-class support.
* The multiclass model is experimental. It requires sufficient distinct speakers in all three classes; the default minimum is three speakers per class before held-out evaluation.
* Reviewer IDs are manually entered profiles, not authenticated user accounts. The application cannot technically enforce blindness, independence or role permissions. These controls must be implemented operationally by the research team.
* Prediction outputs are research hypotheses, not determinations of truth, intentional deception, honesty, credibility or intent. Do not use for consequential decisions.

Output files

* `data/processed/reviewer\\\\\\\_annotations.csv` — append-only reviewer annotation history.
* `data/processed/adjudication\\\\\\\_resolutions.csv` — append-only final resolution history.
* `models/multiclass\\\\\\\_random\\\\\\\_forest\\\\\\\_\\\\\\\_<feature\\\\\\\_variant>.joblib` — per-modality three-class Random Forest bundles.
* `results/evaluation\\\\\\\_summary.json` — binary and three-class evaluation summaries.
* `data/processed/model\\\\\\\_predictions.csv` — saved model outputs, model type and score-caution metadata, separate from evidence labels.

Test and validation note

The v0.7.0 package includes automated tests for independent annotation history, Cohen's kappa, nominal Krippendorff's alpha, minimum reviewer requirements, unresolved-case exclusion, three-class model training and exact prediction label mapping. Passing software tests does not establish scientific validity or performance on the research corpus. The full Streamlit interface and heavyweight audiovisual inference dependencies must be exercised on the target Windows computer.

10\. M2RF motive target and study-profile alignment

The thesis-aligned M2RF target is `truth`, `intentional\\\\\\\_lie`, and `uncertain\\\\\\\_unintentional\\\\\\\_falsehood`, displayed as Predicted Truth, Predicted Lie, and Predicted Uncertain. The factual evidence status is stored separately (`verified\\\\\\\_truth`, `verified\\\\\\\_falsehood`, `indeterminate`). A statement can only enter the motive model when the factual status and motive adjudication align, the motive assessment is resolved, two or more reviewers have supplied valid motive ratings, and the adjudicator has documented independent support. Reviewers and the adjudicator must cite a separate motive-evidence reference for Intentional Lie and Uncertain cases. Unknown motive is excluded rather than forced into Uncertain.

The configured visual feature schema contains the original 17 AUs (AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15, AU20, AU23, AU24, AU25, AU26, AU45). The application uses the detector's per-frame output to preserve frame observations and compute statement-level AU medians. The original target of 3,720 frame observations and 89 participants is represented by blank import templates; the real observation values and participant mappings must be supplied by the research team. The 3,720 frame rows are not treated as 3,720 independent statements.

The application configures 18 canonical LIWC study fields. The supplied Chapter Three explicitly names 13 categories while the abstract states 18. Five configured candidate fields (insight, cause, discrepancy, family and friends) must be checked against the original LIWC-22 export/codebook before claiming exact historical feature reproduction.

Run `INSTALL\\\\\\\_BENCHMARK\\\\\\\_MODELS\\\\\\\_CPU.bat` before the five-algorithm comparison. The M2RF primary comparison uses 17 FACS AUs + 18 LIWC variables (35 features). The outer split uses five-fold stratified group partitioning (approximately 80:20 test share) by participant, and the inner model search requests ten-fold stratified group CV. If the class-by-participant distribution cannot support ten valid folds, training stops with a diagnostic rather than silently using row-wise validation or fewer folds.

v0.8.0 — Motive-aware M2RF and original-study schema alignment

Primary research target

The primary M2RF model is now a motive-aware three-class experiment:

* `truth` → **Predicted Truth**: factual evidence status is `verified\\\\\\\_truth`.
* `intentional\\\\\\\_lie` → **Predicted Lie**: factual evidence status is `verified\\\\\\\_falsehood`, and independent contextual evidence supports deliberate intent to mislead.
* `uncertain\\\\\\\_unintentional\\\\\\\_falsehood` → **Predicted Uncertain**: factual evidence status is `verified\\\\\\\_falsehood`, and independent contextual evidence supports a non-deliberate error (for example, a supported memory lapse or misunderstanding).

`motive\\\\\\\_unresolved` remains a separate annotation outcome and is excluded from supervised M2RF training. A false factual claim alone is insufficient to label Intentional Lie. FACS, EfficientNet or LIWC values, nervousness, denial or a later conviction are not, by themselves, evidence of intention.

Original study feature schema and cohort profile

* The configured FACS feature list is the original 17-AU list: AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15, AU20, AU23, AU24, AU25, AU26 and AU45. The current Py-Feat Detectorv2 output may omit AU45 (blink); the app keeps AU45 missing and provides a coding-source workflow for independent human FACS or validated external coding. It is never substituted with another AU.
* The configured LIWC schema contains 18 columns. The supplied Chapter Three names 13 categories explicitly. The five additional configured candidate columns (insight, cause, discrepancy, family and friends) remain provisional until verified against the original LIWC-22 export/codebook.
* The application includes an 89-slot participant register and a blank 3,720-row frame-observation template. These are import templates, not populated historic research data.
* Frame-level AU observations are retained separately. The primary modelling unit remains a timestamped statement: frame-level AU values are aggregated to statement-level medians, then joined once with that statement's LIWC features. Frames are not treated as independent speakers or independent test observations.
* Statement editing now supports a stable `participant\\\\\\\_id`; the motive model requires it and groups evaluation by participant rather than a per-interview speaker label.

Five-algorithm multiclass comparison

The primary comparison uses the original 35-feature FACS(17)+LIWC(18) fused matrix and includes Random Forest (M2RF), multiclass RBF-SVM, XGBoost, CatBoost and LightGBM. The latter three are optional CPU dependencies installed using `INSTALL\\\\\\\_BENCHMARK\\\\\\\_MODELS\\\\\\\_CPU.bat`. A scikit-learn-compatible CatBoost adapter supports GridSearchCV across differing estimator-tag API versions.

The evaluation uses a stratified, participant-grouped five-fold outer split, with one fold held out as an approximately 80:20 test partition. Hyperparameter selection uses ten-fold stratified participant-grouped CV within the training portion. If each class does not have enough independent participant groups for ten valid folds, or any fold lacks one of the three classes, training stops with a diagnostic. It does not silently fall back to statement-level random splitting.

Metrics include accuracy, balanced accuracy, macro precision/recall/F1, weighted F1, per-class precision/recall/F1, confusion matrices and grouped-CV macro F1. The same outer participant partition is used for each available algorithm.

Interpretation of the model name

“Motive-Driven Multiclass Random Forest (M2RF)” accurately describes the primary experiment as a Random Forest trained to predict the three independently adjudicated motive-related target classes. Scikit-learn Random Forest already supports multiclass targets natively; therefore, the application does not claim that a new tree-splitting algorithm or a mathematical extension of Random Forest has been invented. The application-specific extension is the evidence/motive ontology, adjudication gates, target encoding, grouped tuning and reproducible evaluation workflow. Any claim of algorithmic novelty beyond this must be supported by a separately specified and experimentally validated algorithmic modification.

Verification boundary

Automated tests and synthetic pipeline tests verify software behaviour only. They do not supply the original 89 participants, 3,720 real observations, original LIWC export or actual model performance results. The five benchmark packages must be installed on the Windows research computer before all five models can be trained. No accuracy figures are pre-populated or claimed.



Important feature-schema note

The original Chapter Three lists only 13 LIWC categories by name, although the abstract specifies 18 features. The five remaining configured fields (insight, cause, discrepancy, family and friends) are provisional until checked against the original LIWC export/codebook. AU45 may require manual/external coding because the current Py-Feat Detectorv2 20-AU output does not include blink AU45. See `docs/M2RF\\\\\\\_IMPLEMENTATION\\\\\\\_ALIGNMENT\\\\\\\_v0.8.0.md` before preparing the main dataset.



v0.8.1 — Primary M2RF interface and reporting alignment

* The app home page, model-training tab and prediction tab now consistently foreground the three primary M2RF classes: Truth, Intentional Lie and Uncertain/non-deliberate falsehood.
* Primary prediction selection contains only the primary M2RF Random Forest bundle.
* Binary and evidence-status classifiers remain available in a separate supporting-experiments expander and cannot be mistaken for primary M2RF predictions.
* Primary M2RF outputs are validated against the only three permitted display labels: Predicted Truth, Predicted Lie and Predicted Uncertain.
* Primary model reports and CSV prediction exports contain only the three official M2RF classes. Supporting prediction history is exported separately.
* `motive\\\\\\\_unresolved` remains an internal review/audit status and is excluded from primary M2RF training; it is not displayed as a prediction class.
* Added a model registry helper and regression tests for primary/supporting model separation and the three-output contract.

