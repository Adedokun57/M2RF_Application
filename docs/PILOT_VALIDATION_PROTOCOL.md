# Pilot Validation Protocol — Version 0.4.0

## Purpose

This module supports a real-world pilot to evaluate whether the application correctly aligns audio transcription, diarised speaker turns, statement boundaries, within-video face tracks, facial Action Unit (AU) measurements and licensed LIWC scores. It is a data-pipeline and measurement-quality pilot, not a test of whether facial or linguistic cues identify deception.

## 1. Pilot scope

Begin with a small set of recordings for which the source rights, institutional ethics decision and participant consent/waiver explicitly cover audio/video processing, ASR, speaker diarisation, facial AU estimation and audiovisual correspondence. For a 16 GB RAM, CPU-first Windows machine, begin with short 1–2 minute excerpts before attempting full recordings. Select varied conditions: clear speech, multiple speakers, overlap, off-screen turns, camera cuts, facial occlusion, low light and relevant language/accent variation. Document all exclusions.

The application uses the original-video time base. It stores audio excerpt start/end boundaries, shifts ASR and diarisation times into absolute interview time, and constrains face/speaker matching and approximate DER to the true processed interval. Do not compare video frames outside the processed audio interval against diarisation silence.

## 2. Pipeline components and independent references

### A. Speech recognition (ASR)

- System: local faster-whisper CPU INT8.
- Output: word-level and phrase-level transcript hypotheses with timestamps and ASR confidence metadata.
- Reference: an independent human-corrected transcript per statement with `statement_id,reference_transcript`.
- Metrics: statement/interview WER with the application's token normalisation; report sample counts, language, accent, conditions and exclusions. The original uncorrected ASR text is retained so later corrections do not lower the reported WER.
- Limitation: ASR quality for Nigerian English, local accents, code-switching, Yoruba or other languages is unknown until measured on the pilot. Human correction is always required.

### B. Speaker diarisation

- System: local pyannote.audio `speaker-diarization-community-1`. It produces anonymous, interview-scoped speaker labels.
- Reference: manually annotated `start_seconds,end_seconds,speaker_id` turns on the original-video timeline.
- Metrics: built-in approximate DER using a 0.1-second grid, configurable collar (default 0.25 seconds) and overlap exclusion. The app clips both reference and hypothesis to the processed audio interval and applies optimal anonymous label mapping.
- Limitation: this DER calculation is diagnostic, not the final thesis metric. For thesis results, use the official pyannote metric implementation or another established metric under a fully specified collar/overlap protocol. Report missed speech, false alarm and speaker confusion where available.
- Word assignment: ASR words are joined to diarisation by temporal overlap. Weak overlap is `UNASSIGNED`; close competing overlap is `AMBIGUOUS`. These are retained rather than forced.

### C. Statement segmentation and speaker assignment

ASR speech turns are not necessarily statement or atomic factual-claim boundaries. Researchers must review and correct transcript text, statement start/end times, speaker pseudonyms and compound claim segmentation. Selected ASR turns imported into the statement workspace are created as pending, indeterminate, excluded-from-training drafts. No factual/evidence label is inferred by ASR or diarisation.

### D. Within-video face-to-speaker association

- System: Py-Feat detects visible faces; geometric bounding-box overlap tracks them temporarily within a single video (`FACE_###`). AU25/AU26 temporal mouth/jaw change is compared with anonymous diarised speech activity; overlap speech is excluded.
- Candidate score: Pearson correlation-like association statistic used for ranking only. It is not a probability, a calibrated confidence or proof of speaker identity.
- Independent reference: one row per diarised speaker with `speaker_id,reference_face_track_id`. Use `OFF_SCREEN`, `NO_VISIBLE_FACE`, `AMBIGUOUS` or `NOT_VISIBLE` where there is no independently identifiable unique face.
- Report: top-1 agreement on scoreable visible-face cases, candidate coverage, and correct abstention for off-screen/ambiguous cases. Report the denominator and exclusions.
- Mandatory review: human visual review is required before a pair becomes confirmed and before its face-track AU values are used as speaker-specific features. There is no cross-video identity matching.

This is a baseline candidate-association heuristic, not a pretrained active-speaker recognition neural network. A later GPU-specific model may be evaluated as a separate method, but it must not be silently substituted into this pilot.

### E. Facial AU extraction and measurement comparison

- System: Py-Feat `Detectorv2` CPU; fixed video-frame sampling; only manually confirmed speaker/face tracks are used for speaker-specific aggregation.
- Quality gates: real positive face detection, finite positive bounding box, complete configured AU vector, no multi-face ambiguity, minimum valid-frame fraction. No-face placeholders and incomplete AU outputs are excluded; missing values remain missing rather than zero.
- Reference: independent human FACS coding by appropriately trained coders on sampled frames and/or statement-level summaries. Reference coders should be blind to automated scores and research evidence label where feasible.
- In-app comparison: one row per statement with `statement_id,speaker_id` and one numeric column per configured AU. Pearson/Spearman association is reported for features with sufficient variation. MAE/RMSE is shown only after explicit confirmation that human and machine outputs are on comparable numerical scales.
- Additional requirements: predefine intensity scale, aggregation (frame/statement) and matching window; double-code an appropriate subset and calculate inter-rater reliability using a statistic suited to the coding design/scale. Correlation alone is not agreement and does not validate FACS.

### F. LIWC execution and transcript alignment

The app supports two routes: (1) run the official LIWC-22 CLI in `wc` mode from Interview Workspace, where the user's separate licence supports it; or (2) process via the licensed LIWC desktop software and import its CSV. The program does not include LIWC code/dictionaries.

For direct CLI execution, the vendor documents an academic CLI companion, requires the LIWC desktop application or licence-validation application to be active, and documents statement-ID and text-column arguments. The application writes a `liwc_key_map.csv` containing statement ID, speaker pseudonym and SHA-256 of exact transcript text. It compares current transcripts against the key map before import. Pilot reporting checks hashes again. Partial-batch imports merge provenance by statement ID; if a new import lacks hashes, the old hash for the affected statement is removed to avoid a false match.

Confirm the licence scope before use. The vendor says academic LIWC licences are for purely academic university research and excludes some research done for, on behalf of, or in conjunction with another entity; other research institutions/settings require an appropriately licensed alternative. Verify the specific University of Ibadan/NISER arrangement with the vendor in writing. Record product version, dictionary, language, mode, settings and source export.

### G. Statement-level cross-modal alignment

The application merges by unique `statement_id` and `speaker_id`, never row order. The per-statement alignment report includes: ASR coverage, ASR speaker overlap, human-reviewed speaker time agreement, ASR WER diagnostic, excerpt boundaries, AU sampled/valid frame counts, AU feature coverage/status, LIWC feature coverage, LIWC transcript-hash status and human-confirmed face link.

If transcript changes, LIWC features are invalidated; if timestamps or face review changes, AU features are invalidated; if speaker ID changes, both modality rows are invalidated. Re-run affected processing and retrain after any data change.

## 3. Independent reference file formats

`pilot_reference_transcripts.csv`:

```csv
statement_id,reference_transcript
INT001_C001,"Human-corrected reference transcript"
```

`pilot_reference_diarisation.csv` (original-video timeline):

```csv
start_seconds,end_seconds,speaker_id
12.40,14.85,SPK_INT001_01
15.10,17.30,SPK_INT001_02
```

`pilot_reference_face_speakers.csv`:

```csv
speaker_id,reference_face_track_id
SPK_INT001_01,FACE_001
SPK_INT001_02,OFF_SCREEN
SPK_INT001_03,AMBIGUOUS
```

`pilot_reference_aus.csv` (one row per statement; AU columns must exactly match configured feature names):

```csv
statement_id,speaker_id,AU01,AU02,AU04,AU05,AU06,AU07,AU09,AU10,AU12,AU14,AU15,AU17,AU20,AU23,AU25,AU26
INT001_C001,SPK_INT001_01,0.1,0.2,0.0,0.1,0.3,0.1,0.0,0.1,0.2,0.1,0.0,0.1,0.0,0.1,0.2,0.1
```

The AU row above is an illustrative file schema only; values are not empirical observations and should not be reused as real data. Use the human coding system approved for the study.

## 4. Human quality-control checklist

The app stores a row for each statement in `data/processed/pilot_validation/<interview_id>/pilot_alignment_review.csv`. Reviewers confirm or leave unconfirmed: transcript correctness, statement boundaries, speaker diarisation, face/speaker correspondence, AU alignment and LIWC alignment. When any check is marked complete, a pseudonymous reviewer code is required. Add explanatory notes for difficult or excluded segments.

## 5. Pilot reporting and acceptance criteria

Pre-specify minimum acceptable thresholds before looking at the pilot outputs. Do not choose thresholds after viewing the scores. The approved protocol should state rules for ASR WER by language/accent, diarisation error, face-link coverage/accuracy/abstention, AU valid-frame coverage and human-reference agreement, LIWC hash/ID/category completeness, review completion and exclusion. Report denominators, missingness, uncertainty, all exclusions and failure categories.

A technically completed pipeline is not evidence of measurement validity. A pilot should proceed to the main study only after systematic timestamp, speaker, face, AU, transcript and LIWC alignment issues are investigated and resolved.

## 6. Ethical and data-protection controls

The app's rights and ethics fields are researcher declarations used as processing gates; it cannot verify approvals. The research team must obtain institutional decisions and source permission before processing. Voice, transcript, face images and diarisation outputs can be identifiable personal data. Store them under approved access controls and encryption; retain consent/linkage keys separately; follow withdrawals/retention rules; do not publish identifiable faces or voices without an appropriate legal/ethical basis.
