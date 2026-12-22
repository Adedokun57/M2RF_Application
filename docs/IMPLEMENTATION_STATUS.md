# Implementation and Verification Status — Version 0.4.0

## Implemented workflows

### Interview and statements
- Register an interview video from local upload or a local Windows path.
- Record source rights, ethics and explicit audio/visual authorisation fields as processing gates; the app cannot independently verify declarations.
- Create/edit timestamped statement/claim records, pseudonymous speaker IDs, transcript text, evidence status, adjudication status, evidence ID and training selection.
- Import selected automatic speech turns as pending, indeterminate statement drafts; human review and claim segmentation are required.

### Local speech transcription and diarisation
- FFmpeg extracts a temporary mono 16 kHz audio derivative.
- faster-whisper CPU INT8 generates word/segment transcript hypotheses with timestamps.
- pyannote.audio Community-1 estimates anonymous voice intervals. Model access requires acceptance of conditions and a Hugging Face read token.
- ASR words are associated with diarised voices through temporal overlap; uncertain assignments are `UNASSIGNED` or `AMBIGUOUS`.
- Original ASR transcript, editable transcript, diarisation turns, speaker mapping and metadata are retained separately.
- Timestamps from audio excerpts are shifted to the original-video time base.

### Within-video face/speaker candidate association
- Py-Feat face detections are tracked geometrically with temporary per-video face-track IDs.
- AU25/AU26 temporal mouth/jaw dynamics are correlated with anonymous speaker activity to rank candidate face/voice pairs.
- Candidate scoring uses only the actual processed audio interval; frames outside that interval do not contribute silence samples.
- Human review confirms/rejects candidate mappings before speaker-specific AU aggregation. No cross-video identity tracking or biometric recognition is performed.

### Facial AU processing
- CPU-first Py-Feat Detectorv2 extracts statement-level AU summaries from human-confirmed face tracks.
- No-face placeholder rows, multi-face frames, invalid bounding boxes and incomplete AU vectors are rejected.
- Quality audit records frame counts, valid fraction and statement timestamps. Missing measurements are not zero-filled.

### LIWC processing
- Transcript export preserves the text and stop words and generates statement ID/speaker/hash keys.
- Where available and licenced, the official LIWC-22 academic CLI can be invoked directly by the app. CLI invocation requires the user's installed software and an active desktop or licence-validation application as specified by the vendor.
- Manual licensed LIWC CSV import remains available.
- Feature imports are ID-based and category-mapped. Transcript SHA-256 hashes are checked before import and in pilot reports.
- Partial-batch provenance is merged; unkeyed replacement imports invalidate old hashes for the affected rows.

### Pilot validation
- Statement-level alignment report includes transcript/diarisation overlap, speaker time agreement, original ASR WER diagnostic, audio interval, AU sampled/valid frames, AU coverage, LIWC coverage and hash status, and manual face-link status.
- Optional WER check against independent human reference text.
- Approximate grid-based DER clipped to the processed audio interval; diagnostic only.
- Face/voice candidate comparison against independent references, with off-screen/ambiguous abstention handling.
- AU automated-vs-human reference comparison, reporting correlations and (only with comparable scales confirmed) MAE/RMSE.
- Human checklist for transcript, statement boundaries, speaker, face link, AU and LIWC alignment.

### Modelling
- Binary supervised modelling still uses only adjudicated, evidence-referenced, explicitly selected verified-truth and verified-falsehood claims. Indeterminate remains an evidence-status category, not a trained behavioural class.
- Modality comparisons use facial-only, LIWC-only and combined features with speaker-grouped evaluation and fold-contained preprocessing.
- Prediction loads features from a stored statement row instead of asking for manual numerical input. Scores are exploratory and not probabilities of deception.

## Verification in build environment

- Python compilation: passed.
- Automated tests: 37 passed.
- New/updated tests cover audio excerpt timestamp shifts, word-speaker overlap, face/speaker time-window clipping, independent face link references, human AU reference comparisons, LIWC CLI execution arguments and partial-batch transcript-hash provenance.
- Tests use synthetic/mock data for ML, Py-Feat detections and validation references.

## Not yet validated on the target research device/data

- The actual Windows machine has not been used to run the UI, installers, Py-Feat model weights, faster-whisper, pyannote or LIWC CLI.
- No real participant recording or research transcript has been processed in this build environment.
- ASR accuracy for Nigerian English, relevant local accents and language/code-switching requires empirical validation.
- Diarisation quality and face/speaker candidate accuracy require independent pilot reference annotation.
- AU estimates require comparison with independently produced human FACS coding and inter-rater reliability assessment.
- LIWC licence scope, dictionary, language, CLI version and category mappings must be verified for the actual institutional project.

## Outstanding before thesis-grade deployment

- Complete a small, authorised real-world pilot and pre-specify threshold criteria.
- Establish independent annotation instructions, multiple annotators and reliability statistics.
- Use robust source-aware and speaker-independent validation, cluster-aware confidence intervals, paired model comparisons, calibration/abstention evaluation and external validation.
- Implement in-app authentication/role-based control, encrypted project storage and a stronger audit trail if a multi-researcher environment is required.
- Confirm all package/model licences and data-protection/ethics requirements.

## Intended use boundary

The application is a research workflow prototype. It must not be used to determine truth, intent, credibility, guilt, individual risk or to support policing, judicial, immigration, employment, disciplinary, security or other consequential decisions.


## v0.5.0 EfficientNet-B0 addition
- Added optional frozen ImageNet EfficientNet-B0 embeddings, aggregated per statement as mean and standard deviation (2,560 features).
- Added a separate `efficientnet_features.csv` source and aligned outer-merge into `features.csv`.
- Added grouped evaluation variants: EfficientNet-only, AU+EfficientNet, LIWC+EfficientNet, and AU+LIWC+EfficientNet.
- Added CPU-only Windows installer.
- Limitation: current extraction samples full video frames, not verified face crops; features may represent scene/context. No face identity recognition, active-speaker recognition or fine-tuning is implemented.


## v0.7.0 — Independent review, reliability and three-class Random Forest

Implemented: append-only reviewer annotations; latest-reviewer-per-statement reliability input; Cohen's kappa for two reviewers; nominal Krippendorff's alpha for three or more; exact percentage agreement; disagreement listing; minimum two-reviewer gate for formal adjudication; resolution history; unresolved-case exclusion; distinct binary and multiclass inclusion flags; dedicated three-class Random Forest training; speaker-grouped outer split and inner CV; per-class evaluation; exact display outputs `Predicted Truth`, `Predicted Falsehood`, `Predicted Indeterminate`; separate low-score-separation warning; and CSV exports.

Limitations: reviewer IDs are manually entered rather than authenticated; independent/blind review cannot be enforced technically; live Streamlit launch and full audiovisual model inference need validation in the target Windows environment; three-class model performance must be assessed on the actual held-out study corpus.
