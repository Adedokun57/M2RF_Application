> **Version 0.3.0 workflow update:** This manual's earlier file-by-file description was prepared for the v0.2.1 prototype. The integrated Interview Workspace and the current end-to-end operating sequence are documented in [`END_TO_END_INTERVIEW_WORKFLOW.md`](END_TO_END_INTERVIEW_WORKFLOW.md). Where this manual describes the former upload-and-manual-prediction dashboard, the v0.3.0 workflow guide and current `app.py` take precedence.

# Multimodal Statement Research Application
## Complete application explanation, file reference and operating manual

**Release documented:** Windows Local Edition v0.2.1  
**Package build date:** 17 December 2026  
**Documentation date:** 18 December 2026  
**Primary environment:** Windows 10/11, Python 3.11–3.13, CPU-first, 16 GB RAM recommended

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [How the application works](#2-how-the-application-works)
3. [Application folder structure](#3-application-folder-structure)
4. [File-by-file explanation](#4-file-by-file-explanation)
5. [Data templates and column meanings](#5-data-templates-and-column-meanings)
6. [Configuration reference](#6-configuration-reference-configsettingsjson)
7. [Dashboard guide](#7-dashboard-guide-apppy)
8. [Command-line workflows and examples](#8-command-line-workflows-and-examples)
9. [Understanding model training and outputs](#9-understanding-model-training-and-outputs)
10. [Installation and routine use](#10-installation-and-routine-use-on-a-16-gb-windows-computer)
11. [Research data protection and operational controls](#11-research-data-protection-and-operational-controls)
12. [Known limitations and issues](#12-known-limitations-and-issues-requiring-attention)
13. [Troubleshooting](#13-troubleshooting)
14. [Backup, maintenance and reproducibility](#14-backup-maintenance-and-reproducibility)
15. [Reference documents](#15-reference-documents-included-in-docs)
16. [First-pilot checklist](#16-practical-checklist-before-the-first-pilot)

---

## 1. Purpose and scope

The Multimodal Statement Research Application is a local Python/Streamlit research prototype for organising and analysing statement-level data that combines (a) automated facial Action Unit (AU) estimates extracted from video and (b) linguistic feature scores exported from a separately licensed LIWC installation.

The application has been designed around the revised research approach: the unit of analysis is an **adjudicated, timestamped factual statement or atomic claim**, not an individual video frame. AU observations from video frames are summarised to the statement level. LIWC scores are imported at the same statement level. The two modalities are aligned using pseudonymous `statement_id` and `speaker_id` keys.

The prototype supports three feature experiments:

1. **Facial-only:** configured AU features.
2. **Linguistic-only:** configured LIWC features.
3. **Multimodal:** AU and LIWC features together.

The primary supervised task is binary classification between `verified_truth` and `verified_falsehood`. The `indeterminate` label is retained as an evidence-status outcome, but is excluded from binary model fitting. Factual falsehood does not, by itself, demonstrate deliberate lying or intent.

### 1.1 Important scientific and ethical boundary

**This application is not a lie detector.** Facial movements and language patterns cannot establish whether a person is telling the truth, lying intentionally, acting deceptively, or is credible. Model outputs are statistical associations learned from a defined research dataset. They must not be used for policing, criminal investigations, immigration, border security, employment, discipline, judicial proceedings, security screening, or other consequential decisions about people.

The software does not determine whether the research labels are correct. It relies on the research team's evidence review, independent annotation, adjudication, rights clearance, ethics approvals and data-governance arrangements.

### 1.2 What the current release is—and is not

| Area | Current status |
|---|---|
| Local Streamlit dashboard | Implemented |
| CSV templates and structural validation | Implemented, with limited validation scope |
| LIWC transcript export and licensed-output import | Implemented as an external export/import workflow |
| Optional Py-Feat AU extraction | Code included; must be installed and validated on the target computer and pilot videos |
| AU/LIWC feature merge | Implemented in command-line tool |
| Three feature-set model comparisons | Implemented in the prototype |
| Speaker-grouped hold-out and grouped training-fold tuning | Implemented, grouped by speaker only |
| Research prediction screen | Implemented as manual feature-entry prototype; not a validated case-analysis interface |
| Automated transcription / speech recognition | Not implemented |
| Automatic YouTube collection or downloading | Not implemented |
| In-app manual annotation and adjudication | Not implemented; CSV templates are provided |
| Inter-annotator reliability calculations | Not implemented |
| Case-/source-aware validation, cluster bootstrap confidence intervals and paired significance tests | Not implemented |
| User accounts, role permissions, encrypted database and full audit log | Not implemented |
| Real-world thesis model/results | Not produced; no real research dataset was supplied |

---

## 2. How the application works

### 2.1 Overall workflow

The intended research workflow is:

1. Obtain institutional ethics clearance, determine any data-protection requirements, and document source permissions/licences.
2. Prepare video, speaker, statement, annotation and evidence metadata using the templates.
3. Divide compound statements into atomic factual claims where appropriate, assign time boundaries, and obtain independent evidence-based labels.
4. Have at least two independent annotators assess claims under a written rubric; adjudicate disagreements. The application currently stores these records only through CSV templates, not through a dedicated annotation interface.
5. Run video-to-AU extraction on an approved local video file and the statement time interval, if the optional Py-Feat dependencies and model weights are installed and approved for the project.
6. Export one transcript file per statement and process those files using the actual licensed LIWC software. Import the resulting LIWC CSV into the application.
7. Merge AU and LIWC features by exact `statement_id` and `speaker_id` keys.
8. Validate the statements and features files. Resolve all issues and warnings before training.
9. Train and evaluate facial-only, linguistic-only and multimodal models using speaker-grouped partitions.
10. Review the saved evaluation summary and model bundles. Describe results with all methodological limitations disclosed.

### 2.2 Component architecture

| Component | Main files | Responsibility |
|---|---|---|
| User interface | `app.py` | Streamlit dashboard and five tabs |
| Command-line interface | `cli.py` | Initialise folders, validate data, extract AUs, export/import LIWC, merge features and train models |
| Data schema | `src/schema.py`, `config/settings.json` | Required statement fields, labels and feature names |
| Data validation | `src/validation.py` | Structural and key-alignment checks |
| Video feature extraction | `src/video_features.py` | Sample video frames and produce statement-level AU summaries via Py-Feat |
| LIWC integration | `src/liwc_integration.py` | Export raw statement transcripts and safely import genuine LIWC output |
| Modelling | `src/modeling.py` | Feature-set experiments, grouped splits, tuning, evaluation and prediction |
| Installation and diagnostics | `.bat` files, `scripts/system_check.py` | Windows environment setup and checks |
| Data-entry templates | `data/templates/*.csv` | Research metadata and feature-file structure |
| Tests | `tests/` | Basic automated checks of schema, template and LIWC logic |

There is no database server. The current release stores project data and outputs as CSV, JSON and Joblib files on the local filesystem.

---

## 3. Application folder structure

The Windows ZIP contains the following files and folders. Some folders are intentionally empty when the package is first extracted; they receive files as the research workflow is used.

```text
Multimodal_Statement_Research_App/
│
├── app.py
├── cli.py
├── requirements.txt
├── pyproject.toml
├── VERSION.txt
├── README.md
├── START_HERE.txt
├── INSTALL_WINDOWS.bat
├── INSTALL_VIDEO_CPU.bat
├── START_APPLICATION.bat
├── CHECK_INSTALLATION.bat
├── run_app.bat
├── .gitignore
│
├── config/
│   └── settings.json
│
├── src/
│   ├── __init__.py
│   ├── schema.py
│   ├── validation.py
│   ├── video_features.py
│   ├── liwc_integration.py
│   └── modeling.py
│
├── scripts/
│   └── system_check.py
│
├── data/
│   ├── templates/
│   │   ├── statements.csv
│   │   ├── videos.csv
│   │   ├── speakers.csv
│   │   ├── annotations.csv
│   │   ├── evidence_records.csv
│   │   └── features.csv
│   ├── raw_videos/
│   ├── frames/
│   └── processed/
│
├── models/
├── results/
├── logs/
│
├── docs/
│   ├── WINDOWS_LOCAL_INSTALLATION.md
│   ├── VIDEO_FEATURES_SETUP.md
│   ├── LIWC_INTEGRATION.md
│   ├── RESEARCH_PROTOCOL.md
│   └── IMPLEMENTATION_STATUS.md
│
└── tests/
    ├── conftest.py
    ├── test_schema.py
    ├── test_liwc_integration.py
    └── test_feature_template.py
```

**Important:** `data/metadata/` is referenced in some example commands but is not created automatically by `cli.py init` in this release. Create it manually and place working copies of the metadata templates there, or use another consistent path and update the commands accordingly.

---

## 4. File-by-file explanation

### 4.1 Root-level files

| File | What it does | When it is used |
|---|---|---|
| `app.py` | Main Streamlit user interface. Builds the five dashboard tabs and calls validation, LIWC import and modelling functions. | Every time the dashboard is launched. |
| `cli.py` | Command-line entry point. Provides `init`, `validate`, `extract-au`, `merge-features`, `export-liwc-inputs`, `import-liwc-export` and `train`. | When operating the data pipeline from PowerShell or Command Prompt. |
| `requirements.txt` | Lists the core Python packages installed by the core installer, including Pandas, NumPy, scikit-learn, Joblib, Streamlit, Matplotlib, Seaborn, OpenCV and Pytest. Py-Feat is intentionally excluded from the core install. | During `INSTALL_WINDOWS.bat`. |
| `pyproject.toml` | Contains project metadata, Python version constraint and Pytest configuration. | Used by Python tooling and test configuration; it is not a separate installer. |
| `VERSION.txt` | Declares this package as `0.2.1 - Windows Local Edition`, build date 17 December 2026. | Release identification. |
| `README.md` | Quick project overview, labels, workflow, commands, LIWC workflow, evaluation notes, limitations and safeguards. | First technical reference after `START_HERE.txt`. |
| `START_HERE.txt` | Brief installation sequence and warnings. | First file a Windows user should read. |
| `.gitignore` | Excludes the virtual environment, caches, generated model bundles, raw videos, frames, processed data, logs and temporary files from Git. It preserves CSV templates. | Relevant if the project is version-controlled. It is not a data-deletion or security tool. |
| `run_app.bat` | Small convenience wrapper that calls `START_APPLICATION.bat`. | Alternative launcher. |

**Release metadata note:** `VERSION.txt` identifies the Windows package as 0.2.1, while `pyproject.toml` still declares project version 0.2.0. This is a metadata inconsistency to correct in a later engineering release; it does not change the runtime workflow described here.

### 4.2 Windows batch files

| File | Detailed functionality | Notes |
|---|---|---|
| `INSTALL_WINDOWS.bat` | Finds the Windows Python launcher; selects Python 3.11, 3.12 or 3.13; creates `.venv` if absent; activates it; upgrades pip/setuptools/wheel; installs `requirements.txt`; runs `python cli.py init`; runs `pytest`; runs `scripts/system_check.py`. | Core installer. Requires Internet for package installation. It does not install LIWC or Py-Feat. |
| `INSTALL_VIDEO_CPU.bat` | Checks for `.venv`; asks for confirmation; installs CPU-only PyTorch wheels and `py-feat`; verifies imports of `torch` and `feat.Detectorv2`. | Optional. Pretrained model weights may download on first extraction, not during this installer. Review weight licensing first. |
| `START_APPLICATION.bat` | Activates `.venv` and starts Streamlit at `127.0.0.1`, with browser usage statistics disabled. | Local-only dashboard launcher. |
| `CHECK_INSTALLATION.bat` | Activates `.venv` and runs `scripts/system_check.py`. | Creates/updates diagnostic JSON in `logs/`. |
| `run_app.bat` | Invokes `START_APPLICATION.bat`. | Convenience alias. |

The installers are Windows command scripts, not a signed Windows executable. Windows SmartScreen or antivirus prompts may depend on your computer's settings. The scripts have not been run on the researcher's actual computer; successful local installation must be verified there.

### 4.3 Python source package (`src/`)

#### `src/__init__.py`

Marks `src` as a Python package so that modules can import one another using paths such as `from src.schema import load_config`. It contains no substantive application algorithm.

#### `src/schema.py`

Provides the shared data definitions:

- `ROOT`: resolves the application root folder from the location of the source file.
- `CONFIG_PATH`: points to `config/settings.json`.
- `load_config()`: reads the JSON configuration.
- `required_statement_columns()`: lists the statement-manifest columns required by the validator.
- `validate_statements(df)`: checks for required columns, populated and unique statement IDs, speaker IDs, supported labels, adjudication status, evidence IDs and valid numeric time boundaries.
- `training_rows(statements)`: keeps rows whose `include_for_training` value is truthy (`true`, `1` or `yes`) and whose label is `verified_truth` or `verified_falsehood`.

The schema validator does not independently review source evidence, annotation quality, consent, licences or ethics approval. It also does not verify every column in every supporting metadata template.

#### `src/validation.py`

Implements `validate_project(statements_path, features_path)`:

- Checks that the statement and feature files exist.
- Reads both CSV files.
- Runs statement-manifest checks from `schema.py`.
- Checks that the feature file contains `statement_id` and `speaker_id`.
- Flags duplicate feature statement IDs.
- Reports statement IDs with no feature row and feature rows that do not appear in the statement manifest as warnings.
- Checks that a statement's speaker ID agrees between the manifest and feature file.

The function is a structural check, not a full ethics or data-quality audit. Missing/extra feature rows are currently warnings, not fatal issues. The model-training function subsequently joins matched rows with an inner join, so unmatched statements can be omitted from model training. Resolve all coverage warnings before training rather than accepting silent row reduction.

#### `src/video_features.py`

Implements optional statement-level facial AU extraction using OpenCV and Py-Feat `Detectorv2`:

- `_get_cpu_detector()` creates and process-caches a CPU detector. Identity recognition is disabled.
- `extract_statement_aus(video_path, start_seconds, end_seconds, sample_interval=0.5, detector=None)` checks the video file and timestamps, opens the video, samples frames at the configured time interval, writes temporary frame images, and calls Py-Feat's detector.
- Frames are accepted for aggregation only when exactly one face detection is returned for that sampled frame. Frames with zero or multiple detections are omitted from the speaker-level AU summary.
- For accepted frames, the function computes the median of each configured AU column over the statement interval.
- It returns AU medians and frame-quality counts: sampled frames, decoded frames, accepted single-face frames, multiple-face frames and valid-frame fraction.
- Temporary JPEG frames are deleted when the temporary directory closes. The `data/frames/` directory is not currently used by this function.

This code does not identify the speaker, track a face across time, identify a person, determine who is speaking, transcribe speech or download videos. A single visible face is not proof that it belongs to the speaker. The research team must ensure that the chosen video segment actually shows the target speaker and must review ambiguous footage. Automated AU estimates are not expert human FACS coding.

The current configured AU list contains 16 features: `AU01`, `AU02`, `AU04`, `AU05`, `AU06`, `AU07`, `AU09`, `AU10`, `AU12`, `AU14`, `AU15`, `AU17`, `AU20`, `AU23`, `AU25` and `AU26`. AU45 is not in this detector configuration and has not been replaced by another AU. Confirm this change in the formal research protocol before main data collection.

Two configuration values are present but are not enforced in the current code: `minimum_face_valid_fraction` (0.25) and `default_abstain_margin` (0.1). In particular, extraction reports the valid-frame fraction but does not automatically reject a statement below the configured 0.25 threshold. Review this metric manually until that gate is implemented and tested.

#### `src/liwc_integration.py`

Implements a strict bridge between the dataset and a separately licensed LIWC product:

- `export_statement_texts(...)` writes one UTF-8 text file for each statement, preserving the original transcript and stop words. It also creates `liwc_key_map.csv` to map LIWC record names to `statement_id` and `speaker_id`.
- `prepare_liwc_export(...)` reads the licensed export as a table, aligns IDs either directly or through the key map, maps configured LIWC category names to actual export columns, checks duplicate IDs and column mappings, converts category fields to numeric values, and records missing-value counts and provenance metadata.
- `import_liwc_csv(...)` wraps the import logic and writes the feature CSV and adjacent metadata JSON.
- `LIWCImportError` provides explicit import errors.

The importer does not calculate LIWC scores, contain a LIWC dictionary, install LIWC, verify the licence, verify the authenticity of an export or perform text preprocessing. It preserves exported numeric values and does not silently fill missing values with zero. The research team must record the actual product release, dictionary/language version and analysis settings.

#### `src/modeling.py`

Implements the experimental model-training and exploratory prediction workflows:

- `_feature_sets(config)` defines facial-only, linguistic-only and combined feature lists.
- `_make_estimators(seed)` defines Logistic Regression, Random Forest and RBF Support Vector Machine candidates and their hyperparameter grids.
- `train_all(statements_path, features_path, min_speakers_per_class=3)` validates the statement manifest; checks the feature file keys; filters training-eligible truth/falsehood statements; joins them with features; groups the split by `speaker_id`; tunes candidate models using grouped cross-validation on the training portion; selects the candidate with the best macro-F1; evaluates it on the held-out speaker fold; saves one selected pipeline per available feature variant; and writes the evaluation summary.
- `predict(bundle_path, feature_row, abstain_margin=None)` loads a saved bundle, checks that required feature keys are supplied, obtains the predicted class and—where supported—uncalibrated class scores, and can apply a prototype score-separation abstention rule.

The outer hold-out split is made using the first fold of `StratifiedGroupKFold`. Grouping is by speaker only; the current code does not group by case, interview, video source or collection source. Model selection uses training speakers only. Candidate models are selected from Logistic Regression, Random Forest and RBF SVM; no CatBoost, XGBoost or custom Random Forest algorithm is implemented in this release.

The pipeline performs median imputation, adds missingness indicators, standardises the resulting features and then fits the selected estimator within the cross-validation pipeline. This reduces preprocessing leakage. However, the implementation does not yet calculate speaker-clustered bootstrap confidence intervals or paired significance tests, and the test fold may be small. Probability-like outputs are not calibrated and must not be described as reliable confidence estimates.

### 4.4 Command-line interface (`cli.py`)

`cli.py` provides the following commands:

| Command | Function |
|---|---|
| `python cli.py init` | Creates `data/templates`, `data/raw_videos`, `data/frames`, `data/processed`, `models`, `results` and `logs`. It does not create `data/metadata`. |
| `python cli.py validate --statements PATH --features PATH` | Runs `validate_project` and prints a JSON report. Returns a non-zero exit code when structural issues are found. If paths are omitted, it checks the starter templates, which are empty and are not a ready-to-train dataset. |
| `python cli.py extract-au --statements PATH --videos PATH --output PATH [--sample-interval 0.5]` | Joins statements to videos by `video_id`; processes adjudicated statement intervals; blocks extraction unless each video row has a permitted `rights_status` and `ethics_status`; calls the Py-Feat helper; writes statement-level AU summaries. |
| `python cli.py merge-features --au-features PATH --liwc-features PATH --output PATH` | Requires keys in both inputs, unique keys, all configured LIWC categories and exactly equal AU/LIWC key sets. Merges one-to-one by `statement_id` and `speaker_id`. It does not silently discard unmatched modality rows. |
| `python cli.py export-liwc-inputs --statements PATH --output-dir PATH` | Writes one unchanged transcript `.txt` file per statement and a `liwc_key_map.csv`. |
| `python cli.py import-liwc-export --export PATH [--key-map PATH] [--record-column NAME] [--column-map JSON] [--output PATH] [--liwc-version TEXT] [--dictionary TEXT] [--analysis-settings TEXT]` | Imports an export from the licensed LIWC product and writes the canonical statement-level LIWC feature file plus metadata. |
| `python cli.py train --statements PATH --features PATH` | Runs the three-feature-variant model training/evaluation workflow and prints the summary JSON. |

The command-line interface does not download YouTube videos or transcribe audio. Video files must already exist locally and be referenced by the `local_video_path` column in `videos.csv`.

### 4.5 Diagnostic script (`scripts/system_check.py`)

Checks the Python version, operating system, total RAM, free disk space and availability of the core importable libraries. It separately checks whether PyTorch and Py-Feat are installed. If PyTorch is importable, it records the PyTorch version and whether CUDA is available. It writes a report to `logs/system_check.json` and prints the results.

The check does not test the quality of the graphics driver, run a video extraction, verify model weights, test LIWC, test the Streamlit user interface in a browser or validate research data. It is a basic environment diagnostic.

### 4.6 Tests (`tests/`)

| File | What it tests |
|---|---|
| `tests/conftest.py` | Adds the project root to the Python import path for tests. |
| `tests/test_schema.py` | Checks a valid statement row, requires adjudication and evidence ID, and confirms `indeterminate` is an acceptable annotation outcome. |
| `tests/test_liwc_integration.py` | Checks LIWC numeric value preservation, missing-category rejection, duplicate column-map rejection, ID-key mapping independent of row order, and transcript export with stop words retained. |
| `tests/test_feature_template.py` | Checks the feature CSV headers match configured features and that AU45/AU43 are not claimed by the selected configuration. |

There are 10 unit tests in this package. They do not comprehensively test the video detector, Windows installer, the rendered Streamlit interface, all CLI error paths or the validity of real research results.

---

## 5. Data templates and column meanings

All templates are header-only CSV files. They are examples of the expected metadata structure, not populated data. Use pseudonymous IDs such as `P001`, `I001`, `V001`, `S001` and `E001`. Never place names, addresses, telephone numbers, identity numbers or direct contact information in the model dataset.

### 5.1 `data/templates/statements.csv`

One row should represent one timestamped factual claim/statement segment.

| Column | Meaning and expected use |
|---|---|
| `statement_id` | Unique pseudonymous identifier for the atomic statement/claim. Required. |
| `speaker_id` | Stable pseudonymous person identifier used to keep all of a person's statements in the same model split. Required. |
| `interview_id` | Identifier for the interview/session. Required by the schema. |
| `video_id` | Links the statement to the video row in `videos.csv`. Needed by AU extraction, although not explicitly required by `validate_statements`. |
| `cohort` | Source group, such as archival/public or consented interview. Record the actual protocol-defined categories. |
| `statement_start_seconds` | Start time of the segment within the local video. Numeric and non-negative. |
| `statement_end_seconds` | End time of the segment; must be later than the start time. |
| `transcript` | Corrected text for that exact statement. LIWC export uses this content unchanged. |
| `language` | Language of the transcript. Confirm the selected LIWC dictionary supports the language. |
| `label` | Exactly one of `verified_truth`, `verified_falsehood` or `indeterminate`. |
| `annotation_status` | Must be `adjudicated` for records accepted by the current statement validator. |
| `evidence_id` | Reference to the supporting evidence record. The validator requires an ID but does not check that the matching evidence file exists. |
| `include_for_training` | Set true only for adjudicated binary records approved for training. Set false for indeterminate or otherwise excluded cases. |

### 5.2 `data/templates/videos.csv`

One row per source video.

| Column | Meaning |
|---|---|
| `video_id` | Unique video key used by `statements.csv`. |
| `interview_id` | Interview/session key. |
| `cohort` | Cohort/source group. |
| `source_type` | Describes public archival, consented recording or another approved source type. |
| `source_url` | Source reference for provenance. This is metadata only; the application does not download from it. |
| `retrieval_date` | Date the team accessed or acquired the source file. |
| `local_video_path` | Path to the video file stored locally. |
| `duration_seconds` | Video duration in seconds. |
| `rights_status` | For AU extraction, accepted values are `approved`, `permitted`, `licensed` or `public_domain`. The label must be supported by a real rights assessment. |
| `ethics_status` | For AU extraction, accepted values are `approved` or `waived`. Use only the institution's actual documented outcome. |
| `processing_status` | Research team's processing state, such as pending, ready, processed or excluded. The current CLI does not interpret this column. |

### 5.3 `data/templates/speakers.csv`

| Column | Meaning |
|---|---|
| `speaker_id` | Pseudonymous speaker ID used in all analytical tables. |
| `cohort` | Cohort/source group. |
| `pseudonymous_participant_code` | Research-only participant reference; do not use a direct identifier. |
| `consent_status` | Consent status or documented archival/ethics basis. |
| `approved_demographic_fields` | Only approved, necessary and minimally identifying characteristics. Avoid unnecessary demographic detail. |
| `interview_count` | Number of interviews/sessions associated with the speaker. |

The current application does not directly read or validate `speakers.csv`; this template supports dataset governance and later development.

### 5.4 `data/templates/annotations.csv`

| Column | Meaning |
|---|---|
| `statement_id` | Claim being annotated. |
| `annotator_id` | Pseudonymous annotator identifier. |
| `proposed_label` | Independent annotator's initial evidence-based label. |
| `evidence_id` | Evidence record considered. |
| `decision_date` | Date the annotator made the decision. |
| `rationale` | Reasoning based on the evidence rubric. |
| `adjudicated_label` | Final label after adjudication. |
| `adjudicator_id` | Pseudonymous adjudicator identifier. |

This file is a record-keeping template only. The present software does not calculate Cohen's kappa/Krippendorff's alpha or manage an annotation workflow.

### 5.5 `data/templates/evidence_records.csv`

| Column | Meaning |
|---|---|
| `evidence_id` | Unique evidence record key. |
| `statement_id` | Claim to which the evidence relates. |
| `evidence_type` | Type of evidence, as defined by the protocol. |
| `source_description` | Description of the evidence source. |
| `source_reference` | Source locator/reference; protect sensitive access details. |
| `access_date` | Date the research team accessed the evidence. |
| `verification_method` | How the claim was checked against the evidence. |
| `verification_notes` | Notes about evidence scope, limitations and contradictions. |

The application currently checks that each statement has a non-blank `evidence_id`; it does not inspect this evidence table or judge its reliability.

### 5.6 `data/templates/features.csv`

One row per statement and speaker, with two key columns followed by 16 AU features and 20 LIWC features. Expected feature count is **36 measurements plus two identifiers**.

- AU feature values are median scores aggregated from accepted frames within the statement interval.
- LIWC feature values must come from the actual licensed LIWC output for that same statement.
- The `statement_id` and `speaker_id` pair must match across the statement manifest, AU file and LIWC file.
- Missing values must remain missing until model-pipeline imputation. Do not create zeros to disguise absent measurements.

The configured LIWC categories are `negemo`, `anx`, `anger`, `sad`, `cogproc`, `insight`, `cause`, `discrep`, `tentat`, `certain`, `senses`, `see`, `hear`, `feel`, `social`, `family`, `friend`, `female`, `male` and `work`.

---

## 6. Configuration reference (`config/settings.json`)

| Setting | Current value / meaning |
|---|---|
| `project_name` | Displayed in the evaluation summary as the project name. |
| `random_state` | `42`; controls repeatability for split/model components that use a random seed. It does not make every external video-model operation deterministic. |
| `positive_label` | `verified_truth`, mapped to numeric class 1. |
| `negative_label` | `verified_falsehood`, mapped to numeric class 0. |
| `indeterminate_label` | `indeterminate`; retained as an annotation outcome but excluded from binary supervised fitting. |
| `au_features` | The 16 configured AU columns listed in Section 5.6. |
| `liwc_features` | The 20 configured linguistic categories listed in Section 5.6. |
| `minimum_face_valid_fraction` | 0.25; currently descriptive configuration only, not enforced by extraction or training. |
| `default_abstain_margin` | 0.1; currently descriptive configuration only. The GUI uses a hard-coded slider default of 0.10. |
| `notes` | Human-readable explanation of feature and detector constraints. |

Do not change the feature names, class labels or random seed without recording the change in the protocol, analysis plan and experiment metadata. A feature-schema amendment should be versioned so that earlier results can be reproduced.

---

## 7. Dashboard guide (`app.py`)

Launch the app and open `http://127.0.0.1:8501`. The dashboard contains five tabs.

### 7.1 Dataset validation

**Inputs:** `statements.csv` and `features.csv` using the file-upload controls.

**What it does:** saves the uploaded files locally as `data/processed/ui_statements.csv` and `data/processed/ui_features.csv`, runs `validate_project`, and displays structural issues, coverage warnings and row counts.

**What it does not do:** verify evidence quality, assess ethics approval, inspect video rights, evaluate consent, check LIWC licence authenticity or verify that feature values were measured correctly.

Uploaded files persist in `data/processed/`; they are not automatically deleted after the dashboard session. Apply the project's retention and cleanup procedures.

### 7.2 LIWC import

**Inputs:** the CSV exported by the licensed LIWC application, and—if the export does not already contain `statement_id` and `speaker_id`—the optional `liwc_key_map.csv` generated by transcript export. The user also selects the LIWC export's document/record ID column and maps each canonical category to its source column.

**Provenance fields:** LIWC product/version, dictionary/language version and analysis settings. Enter the actual values from the LIWC product. Missing provenance is flagged, but the application cannot verify it.

**Outputs:** `data/processed/liwc_features.csv` and `data/processed/liwc_features.metadata.json`, with download buttons for both.

**Safeguards:** rejects missing category mappings, reused source columns, ambiguous statement IDs and duplicate statement records. It does not tokenise, strip stop words, scale, normalise or fill missing scores with zero.

### 7.3 Model training and evaluation

**Inputs:** statement manifest and statement-level feature CSV.

**Action:** clicking “Train and evaluate” writes uploaded files to `data/processed/train_statements.csv` and `data/processed/train_features.csv`, calls `train_all`, and displays the resulting JSON summary.

**Model variants:** facial-only, linguistic-only and multimodal.

**Candidate estimators:** Logistic Regression, Random Forest and RBF SVM. For each feature set, grouped cross-validation selects the model with the highest macro-F1 on training speakers. The selected pipeline is tested on a held-out group of speakers.

**Outputs:** one `.joblib` model bundle for each successfully trained feature variant under `models/`, and `results/evaluation_summary.json`.

The UI does not automatically force a separate validation-tab run first. Run validation yourself and resolve all warnings before training. The current training code uses an inner join, so unmatched rows can otherwise be dropped from the training dataset.

### 7.4 Research prediction

Lists `.joblib` bundles already saved in `models/`, lets the user select one, and provides number fields for each feature expected by that model. It then runs `predict()` and displays the predicted binary class, uncalibrated model scores and optional experimental abstention output.

**Critical limitation:** each numeric input currently starts at `0.0`. Unless the researcher replaces those values with real, correctly prepared statement-level features, the screen will run a prediction on zeros. Those zeros are treated as actual numeric inputs, not as missing measurements. This screen should therefore be treated as a developer/exploratory interface, not used for substantive research interpretation. The margin control is also experimental and has not been validated or calibrated.

Use only model bundles created by this application. Loading untrusted Joblib/pickle files can execute unsafe code. Never upload or open an untrusted `.joblib` bundle.

### 7.5 Method & safeguards

Displays the current label definitions, analysis unit, modality and privacy safeguards, and general limitations. This page is informational; it does not enforce institutional approvals or conduct a data-protection assessment.

---

## 8. Command-line workflows and examples

Run commands from the project root after activating `.venv`, or use the full path to the environment's Python executable.

### 8.1 Initialise the project folders

```powershell
python cli.py init
```

Creates the standard data, model, result and log folders. Create `data\metadata` yourself if using the example folder arrangement below.

### 8.2 Recommended working metadata setup

```text
data/
├── templates/        # untouched header-only starter CSVs
├── metadata/         # working copies of statements.csv, videos.csv, etc. (create manually)
├── raw_videos/       # cleared local source videos
├── processed/        # generated LIWC/AU/merged features and training inputs
└── frames/           # reserved folder; current extractor uses temporary files instead
```

### 8.3 Prepare LIWC input transcripts

```powershell
python cli.py export-liwc-inputs `
  --statements data/metadata/statements.csv `
  --output-dir data/processed/liwc_inputs
```

The command writes one text file per statement and `liwc_key_map.csv`. It preserves text and stop words. Use transcripts that have been corrected and approved for analysis. The exporter itself does not enforce annotation, consent or rights approval.

### 8.4 Run LIWC outside this application

Use your actual licensed LIWC installation. Process one statement per document. Preserve a stable document/file identifier in the export. Export the configured 20 categories, and keep the product/dictionary version and settings in your research log.

### 8.5 Import the licensed LIWC export

```powershell
python cli.py import-liwc-export `
  --export path/to/licensed_liwc_export.csv `
  --key-map data/processed/liwc_inputs/liwc_key_map.csv `
  --record-column Document `
  --output data/processed/liwc_features.csv `
  --liwc-version "ENTER_ACTUAL_VERSION" `
  --dictionary "ENTER_ACTUAL_DICTIONARY" `
  --analysis-settings "ENTER_ACTUAL_SETTINGS"
```

If the LIWC export already includes `statement_id` and `speaker_id`, omit `--key-map` and `--record-column`. If the LIWC export column names are different from the canonical categories, use `--column-map` with a JSON map from canonical category to the exact exported header.

### 8.6 Extract statement-level facial AUs

First ensure `videos.csv` has the correct local paths and documented rights/ethics status. Then:

```powershell
python cli.py extract-au `
  --statements data/metadata/statements.csv `
  --videos data/metadata/videos.csv `
  --output data/processed/au_features.csv `
  --sample-interval 0.5
```

The default samples at 0.5-second intervals. A shorter interval samples more frames and can take more time. Use a small cleared pilot before processing the main dataset. The CLI requires Py-Feat to be installed and may trigger model-weight downloads on first extraction.

### 8.7 Merge modalities

```powershell
python cli.py merge-features `
  --au-features data/processed/au_features.csv `
  --liwc-features data/processed/liwc_features.csv `
  --output data/processed/features.csv
```

This operation requires exact equality of the AU and LIWC statement/speaker key sets. Fix missing, extra or inconsistent IDs; do not resolve them by row order.

### 8.8 Validate and train

```powershell
python cli.py validate `
  --statements data/metadata/statements.csv `
  --features data/processed/features.csv

python cli.py train `
  --statements data/metadata/statements.csv `
  --features data/processed/features.csv
```

Review the validation report and ensure no warnings about unmatched statements/features remain. Training saves model bundles in `models/` and an evaluation summary in `results/evaluation_summary.json`.

---

## 9. Understanding model training and outputs

### 9.1 Training population

The modelling function keeps rows whose `include_for_training` field is truthy and whose labels are `verified_truth` or `verified_falsehood`. It requires at least three independent speakers in each class by default. Indeterminate records are excluded from the binary model fit but should remain documented and reported in the research dataset.

### 9.2 Feature sets and estimators

| Variant | Input columns | Research comparison question |
|---|---|---|
| `facial_only` | 16 AU columns | How does the selected model perform using AU estimates alone? |
| `linguistic_only` | 20 LIWC columns | How does it perform using LIWC categories alone? |
| `multimodal` | 16 AU + 20 LIWC | Does combining the two sets change measured performance? |

For each feature variant, the program compares:

- Logistic Regression (`C` grid: 0.1, 1.0, 10.0)
- Random Forest (400 trees; `max_depth` grid: None, 8, 16; balanced class weights; minimum leaf size 2)
- RBF Support Vector Machine (`C` grid: 0.1, 1.0, 10.0; `gamma`: scale or auto)

The selection metric is macro-F1 in grouped cross-validation on training speakers. The held-out test speakers are not used for this candidate selection.

### 9.3 Splitting and leakage control

The current outer split uses `StratifiedGroupKFold` grouped by `speaker_id`, with the first fold reserved as the test set. Every statement from a given speaker remains in one side of the split. A second grouped cross-validation is used within the training speakers for model selection.

Imputation and scaling are inside the scikit-learn pipeline and are fitted within the training folds. This is designed to reduce preprocessing leakage.

**Remaining limitation:** grouping is only by speaker. If several speakers occur in the same case, interview, video, channel or source, correlated material may still occur across train and test sets. A thesis-grade final analysis should use source-/case-aware grouping where feasible and document the split protocol. The current software does not implement that higher-level grouping.

### 9.4 Metrics

The evaluation summary may contain:

- Accuracy
- Balanced accuracy
- Precision, recall and F1 for the `verified_truth` class
- Macro-F1
- Confusion matrix using class 0 = `verified_falsehood` and class 1 = `verified_truth`
- Classification report
- ROC-AUC and PR-AUC when both test classes are represented and scores are available

The code does not currently calculate speaker-clustered bootstrap confidence intervals, formal paired significance tests, calibration curves or calibrated probabilities. Small speaker counts can make metrics unstable. Always report the numbers of independent speakers and statements in each partition alongside the metrics.

### 9.5 Saved model bundles

Each successful feature variant is saved as a Joblib file:

- `models/facial_only.joblib`
- `models/linguistic_only.joblib`
- `models/multimodal.joblib`

A bundle stores the fitted preprocessing/model pipeline, variant name, selected estimator, feature names, class mapping, configuration, held-out evaluation metrics, train/test speaker lists and a warning about research-only interpretation. These files are outputs of the local model-building process, not portable validated instruments.

### 9.6 Evaluation summary

`results/evaluation_summary.json` contains the experiment name, split description, train/test speaker lists, number of statements, class mapping, policy for indeterminate records and per-variant status, selected model, grouped cross-validation macro-F1, metrics and feature count. Variants can be marked `not_trained` if features are absent or if the training data are insufficient.

Do not copy synthetic smoke-test metrics or an earlier thesis result into the new thesis as if it came from a real dataset. Only report results from the approved, documented final experiment.

---

## 10. Installation and routine use on a 16 GB Windows computer

### 10.1 Requirements

- Windows 10/11 64-bit.
- Python 3.11 64-bit recommended; installer also accepts 3.12 or 3.13.
- 16 GB RAM is a workable starting point; close memory-intensive applications during video extraction.
- SSD storage and sufficient free capacity for videos, model weights, processed data and backups. The guide recommends at least 10 GB free for software and initial model downloads, with more storage needed for the actual dataset.
- Internet connection during initial package installation and first model-weight download.

The package is CPU-first. It does not need an NVIDIA GPU to run the core app or the configured CPU AU extraction. CPU video processing may be slower.

### 10.2 Install the core application

1. Install Python 3.11 64-bit from the official Python website. Ensure the Python Launcher and pip are enabled.
2. Extract the ZIP to a simple local path, e.g. `C:\Research\Multimodal_Statement_Research_App`.
3. Double-click `INSTALL_WINDOWS.bat`.
4. Wait for dependency installation, project folder initialisation, automated tests and system diagnostics to finish.
5. Double-click `START_APPLICATION.bat`.
6. Open `http://127.0.0.1:8501` if the browser does not open automatically.

### 10.3 Install optional AU/video support

1. Read `docs/VIDEO_FEATURES_SETUP.md`.
2. Confirm Py-Feat code and the exact pretrained model-weight licence allow the intended research use.
3. Double-click `INSTALL_VIDEO_CPU.bat` and confirm.
4. The script installs CPU-only PyTorch and Py-Feat and checks that their imports work.
5. The first actual extraction may download model weights and cache them locally.
6. Run `CHECK_INSTALLATION.bat` to record the environment.

### 10.4 LIWC installation

LIWC is a separate proprietary product and is not in the ZIP. The team must obtain the appropriate product and dictionary licence, install the authorised LIWC release, run the statements as individual text records, export the configured category data, and import the resulting CSV. The application intentionally does not assume a guessed executable or dictionary path.

### 10.5 Local access

`START_APPLICATION.bat` binds Streamlit to `127.0.0.1`, so it is intended for the same computer only. It is not a public website and does not expose a remote service by default. Other people who can sign in to the same Windows account or access the files may still be able to access research data; local hosting is not a substitute for Windows account security or disk encryption.

---

## 11. Research data protection and operational controls

The software does not itself provide encrypted storage, user roles, secure consent management, a database access-control layer or a full audit trail. The research team must:

- Store re-identification keys, contact information and signed consent forms separately from analysis files.
- Use pseudonymous speaker/interview/video/statement IDs in analytical CSVs.
- Use Windows device encryption/BitLocker where available and encrypted external backups.
- Restrict Windows account and folder access to authorised researchers.
- Define retention, deletion, withdrawal and incident-response procedures under institutional approval.
- Keep records of source URL, retrieval/access date, permissions, licence, ethics decision and processing status.
- Avoid placing identifiable raw video/audio in synchronised consumer cloud folders unless the institution has approved that location and processing arrangement.
- Preserve the original transcript and an audit record of any human correction; do not silently rewrite source speech.
- Keep LIWC product/dictionary details and Py-Feat model-weight provenance with the research records.

The `logs/` folder currently records installation diagnostics, not a comprehensive log of every research action. The `.gitignore` rules reduce accidental Git commits of raw/processed data but do not encrypt, delete or prevent copying of files.

---

## 12. Known limitations and issues requiring attention

The following items should be understood before the package is used for substantive thesis experiments.

1. **No real dataset is included.** All templates are header-only. No thesis-level accuracy or substantive scientific result has been produced by this package.
2. **No automatic video collection or transcription.** The team must lawfully obtain local videos and prepare corrected, statement-level transcripts and timestamps.
3. **Face-to-speaker association is not solved.** The extractor accepts exactly-one-face frames but cannot identify whether that face is the speaker. Human review and strict source/scene criteria are needed.
4. **AU feature specification changed.** The current detector configuration has 16 AUs and does not include AU45. Confirm and justify the final feature set in the thesis protocol.
5. **Face-validity threshold not enforced.** The configuration has `minimum_face_valid_fraction=0.25`, but the current extractor only reports the fraction. A human must review low-coverage statements.
6. **LIWC is external.** It must be installed/licensed separately. The importer cannot prove the licence or authenticity of the CSV.
7. **Metadata templates exceed automated validation.** The speaker, video, annotation and evidence CSV files are useful templates, but the current validator does not perform a full cross-table audit of them.
8. **Feature coverage warnings matter.** The validator warns when a statement has no feature row. `train_all` uses an inner join; unmatched rows may be omitted. Resolve coverage differences and calculate an explicit data-flow accounting before training.
9. **Grouping only by speaker.** The model code does not yet group by case, interview, source video or channel. Source/case dependence requires a stronger evaluation design.
10. **No uncertainty intervals or significance tests.** Confidence intervals and paired model comparisons remain further work.
11. **No calibration.** Model scores are uncalibrated. The abstention margin is an experimental heuristic, not a validated uncertainty measure.
12. **Prediction input defaults to zero.** The current manual feature-entry screen initializes values to zero. It should not be used for substantive inference unless all inputs are replaced by authentic, correctly aligned feature values. A future safer version should support validated CSV input and explicit missing values.
13. **No full annotation interface or reliability statistics.** The templates must be managed outside the application until those modules are implemented.
14. **No full privacy/security layer.** The app is local-only by default but has no application-level accounts, role permissions, encryption or full audit logging.
15. **Windows installation not yet confirmed on the user's PC.** Batch scripts and Py-Feat model execution need target-machine verification.
16. **Package version metadata mismatch.** The release file says 0.2.1 while `pyproject.toml` says 0.2.0.

These are not merely documentation details. They define the boundary between a research software prototype and a fully validated research instrument. Do not conceal these limitations in a thesis or report.

---

## 13. Troubleshooting

| Symptom | Likely cause | Suggested action |
|---|---|---|
| `py` is not recognised | Windows Python Launcher is missing or not on PATH. | Reinstall Python and enable the Python Launcher; open a new terminal. |
| Supported Python not detected | Only an unsupported Python version is installed. | Install Python 3.11, 3.12 or 3.13 64-bit. |
| Core installer fails | Network, permissions, package resolution or disk-space issue. | Read the console error; check Internet, free disk space and Python; rerun after correcting the issue. |
| Dashboard does not start | `.venv` is missing/corrupt or dependencies failed. | Run `CHECK_INSTALLATION.bat`; if necessary close the app, remove only `.venv`, and rerun `INSTALL_WINDOWS.bat`. Do not delete research folders. |
| Py-Feat import error | Optional video stack not installed or incompatible dependency. | Run `INSTALL_VIDEO_CPU.bat` after core install and review official Py-Feat instructions. |
| Model-weight download fails | Network access, repository availability or licence issue. | Confirm permitted official access and Internet; do not use unverified third-party weights. |
| AU columns missing | Installed detector output differs from configured schema. | Stop extraction. Check the Py-Feat version/output columns and amend the protocol/config deliberately; do not substitute zeros or another AU. |
| LIWC category missing | Export does not include a configured category or column mapping is incorrect. | Re-export the right variables or map the canonical category to the exact correct export column. |
| LIWC IDs do not match | Filename/document ID differs from `liwc_key_map.csv`. | Correct the key map; never align rows by order. |
| AU/LIWC merge fails | One modality has missing, duplicate or extra IDs. | Reconcile exact `statement_id` and `speaker_id` coverage before merge. |
| Model says too few speakers | Not enough independent speakers per class, or grouping leaves too few per training fold. | Collect additional independent speakers or report that data do not support this evaluation. Do not switch to random row-level splitting. |
| Prediction seems implausible | Feature values missing, incorrectly scaled, or left at default zero. | Do not interpret the output; verify the feature row and model bundle. |

---

## 14. Backup, maintenance and reproducibility

### 14.1 What to back up

Back up the following according to the approved retention plan:

- Final approved metadata manifests and annotation/evidence records.
- Original locally held videos, only where retention is authorised.
- Corrected transcripts and transcript provenance.
- AU features, LIWC features, merged feature files and LIWC metadata JSON.
- `config/settings.json` and a copy of the exact application release.
- `models/*.joblib` and `results/evaluation_summary.json`.
- `logs/system_check.json` and relevant experiment records.

Keep direct identity linkage and consent records separate with stricter controls. Encrypt backup media. Test restoration periodically.

### 14.2 Reproducible experiment record

For each research run, record at least:

- Application version and source-code checksum/commit.
- Python version, operating system and dependency versions (`pip freeze` output).
- LIWC product release, dictionary release, language, selected variables and analysis settings.
- Py-Feat version, detector/model names, model-weight release and licence.
- Data manifest version, exclusion rules, annotation rubric and adjudication version.
- Feature schema/configuration and any manual changes.
- Speaker, case and source grouping rules; exact train/test IDs.
- Random seed, selected estimators and hyperparameters.
- Metrics, confusion matrices, exclusions, warnings and deviations from the protocol.

### 14.3 Safe update approach

Before replacing the application code, back up `data`, `models`, `results`, `logs` and the current `config/settings.json`. Do not delete these folders when rebuilding `.venv`. Avoid changing feature columns after model training without creating a new model version and recording the protocol amendment.

---

## 15. Reference documents included in `docs/`

| Document | Scope |
|---|---|
| `docs/WINDOWS_LOCAL_INSTALLATION.md` | Windows installation, usage, AU schema note, troubleshooting and backup guidance. |
| `docs/VIDEO_FEATURES_SETUP.md` | Optional CPU PyTorch/Py-Feat installation, first extraction, detector outputs and model-weight licensing cautions. |
| `docs/LIWC_INTEGRATION.md` | LIWC export workflow, key mapping, column mapping, import safeguards and provenance requirements. |
| `docs/RESEARCH_PROTOCOL.md` | Research aim, analysis unit, evidence labels, cohorts, annotation reliability approach, extraction, evaluation, sample size and ethics. |
| `docs/IMPLEMENTATION_STATUS.md` | Implemented features, build-environment tests and outstanding validation/development tasks. |

This complete manual consolidates those guides and provides the file-level reference. In case of conflict between this manual and code, the delivered code determines actual runtime behaviour; report the discrepancy for correction rather than assuming the feature works.

---

## 16. Practical checklist before the first pilot

- [ ] Install the core application and run `CHECK_INSTALLATION.bat`.
- [ ] Confirm the dashboard opens locally.
- [ ] Copy templates into working metadata files; do not edit the only original templates.
- [ ] Obtain written institutional ethics determination and document source rights/licences.
- [ ] Finalise the evidence rubric and statement segmentation protocol.
- [ ] Complete independent annotations and adjudication before training.
- [ ] Decide and document the final AU feature set, including the AU45 omission.
- [ ] Confirm Py-Feat model-weight terms and test a small cleared video pilot.
- [ ] Confirm the visible face actually corresponds to the target speaker for every segment.
- [ ] Confirm LIWC licence scope, release, dictionary and language coverage.
- [ ] Export and import genuine LIWC results; inspect the metadata JSON.
- [ ] Merge AU and LIWC only after exact statement/speaker key matching.
- [ ] Run validation and resolve all warnings before training.
- [ ] Check independent speaker counts and whether higher-level grouping by case/source is needed.
- [ ] Run a pilot model experiment and review all exclusions, split IDs and metrics.
- [ ] Do not use the exploratory prediction tab with default zero values.
- [ ] Back up approved research data and experiment metadata securely.

---

**End of manual.**


---

## Version 0.3.0 implementation update: `src/project.py` and integrated Interview Workspace

The following is the current v0.3.0 implementation. It supersedes the earlier dashboard section and the former manual numeric-entry prediction limitation described in the v0.2.1 baseline below.

### `src/project.py`

This module is the local project-workspace and interview-processing layer.

- `ensure_project_structure()` creates the project folders and initialises working `videos.csv` and `statements.csv` from the templates.
- `load_videos()` and `load_statements()` load the project metadata while keeping pseudonymous IDs as strings.
- `register_interview_video()` registers a unique interview/video pair and copies either uploaded bytes or an existing local file path into `data/raw_videos/<interview_id>/`.
- `save_interview_statements()` saves timestamped statement rows, validates timestamps/transcript/speaker IDs, and invalidates affected stored features when speaker, timestamps, transcript, review status or statement membership changes.
- `extract_interview_aus()` checks source-rights and ethics status, checks the per-statement manual face/speaker review flag, extracts statement-level AU features and writes quality status information for the UI.
- `upsert_au_features()` and `upsert_liwc_features()` maintain their respective modality files and refresh the combined feature table.
- `merge_feature_sources()` outer-joins by statement and speaker IDs. It preserves missing measurements and rejects speaker-ID disagreement; it never invents zero values.
- `invalidate_trained_models()` removes model bundles and the latest evaluation summary when project data changes, requiring a fresh training run.

### Current dashboard sequence

1. **Interview workspace:** register/select an interview, view the local video, add/review timestamped statements, record face/speaker manual review, extract AU measurements, export statement transcripts for LIWC, import licensed LIWC output and inspect the aligned feature rows.
2. **Dataset validation:** validate the saved project manifests and feature alignment.
3. **Model training & evaluation:** train from the saved `data/metadata/statements.csv` and `data/processed/features.csv`; draft/pending statements can remain in the project but are not included in supervised training.
4. **Research prediction:** select a trained model and a stored statement. The application retrieves the corresponding feature row and runs the model. Numeric feature entry is no longer required. Prediction is blocked if the model's feature coverage is below the configured threshold.
5. **Method & safeguards:** read the active labels, workflow controls, ethics and limitations.

### Additional persisted files

- `data/metadata/videos.csv`: interview/video registry.
- `data/metadata/statements.csv`: timestamps, transcript, evidence status, training inclusion and manual speaker-face review fields.
- `data/processed/au_extraction_audit.csv`: per-statement frame counts, valid-frame fractions, extraction status and manual review flag.
- `data/processed/liwc_inputs/<interview_id>/`: transcript `.txt` files plus a `liwc_key_map.csv` supporting record IDs with or without `.txt` extension.
- `data/processed/au_features.csv`: statement-level facial feature source.
- `data/processed/liwc_features.csv`: statement-level imported licensed LIWC feature source.
- `data/processed/features.csv`: combined AU/LIWC feature matrix.
- `data/processed/liwc_import_<interview_id>.metadata.json`: interview-specific LIWC provenance.
- `logs/model_invalidation.txt`: reason saved model bundles were invalidated after data changes.

See `END_TO_END_INTERVIEW_WORKFLOW.md` for the current operator instructions. The previous `COMPLETE_APPLICATION_MANUAL_v0.2.1_LEGACY.docx` remains only as a historical reference for the earlier prototype.
