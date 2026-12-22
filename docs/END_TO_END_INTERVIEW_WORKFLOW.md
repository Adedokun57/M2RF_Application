# End-to-End Interview Workflow — Version 0.4.0

This guide describes the current Windows local workflow from a video interview through automatic transcript/diarisation support, human statement review, experimental face-track association, facial AU extraction, LIWC processing, pilot validation, model fitting and exploratory prediction.

## 1. Install the three local environments/components

1. Run `INSTALL_WINDOWS.bat` for the core Streamlit application.
2. Run `INSTALL_VIDEO_CPU.bat` for CPU PyTorch/Py-Feat if AU extraction is required. Review package and model-weight licences.
3. Install FFmpeg for Windows and ensure `ffmpeg.exe` is on PATH.
4. Run `INSTALL_AUDIO_CPU.bat`. This creates `.audio_venv` separately from the app environment and installs CPU PyTorch, faster-whisper and pyannote.audio.
5. Start the dashboard with `START_APPLICATION.bat`. It binds to `127.0.0.1`.

The first ASR/diarisation run downloads and caches model files. After caching, inference takes place locally. pyannote Community-1 requires that you accept its Hugging Face model conditions and provide a read token at run time. The token is passed to the audio worker process and is not saved by the app.

## 2. Register an interview and confirm processing authority

Open **Interview Workspace** and register one video. Provide unique interview/video IDs, source type, source-rights status, institutional ethics status and the specific authorisation field for audio/visual processing. The app uses these researcher-entered declarations as processing gates; it does not independently inspect permission letters or licences. Approval must cover voice processing, automatic transcription, diarisation, facial feature extraction and audiovisual correspondence where those are used.

The video is stored locally under `data/raw_videos/<interview_id>/`. Keep direct identifiers and consent/linkage files outside the analysis workspace.

## 3. Run automatic speech transcription and speaker diarisation

Open **Audio & Speaker Analysis** and select the registered interview.

- Choose the Whisper model. For the 16 GB RAM CPU computer, start with `base` and a 1–2 minute excerpt.
- Select the language code. Whisper language/accent performance must be validated on the actual pilot language; automatic transcription is a hypothesis.
- Choose transcription-only if diarisation is not authorised or not required. Otherwise, enter the temporary Hugging Face read token after accepting pyannote Community-1 model conditions.
- Process the full audio or specify a bounded excerpt. The app clips face/speaker matching and pilot DER diagnostics to the exact processed audio interval. All timestamps are stored on the original-video timeline.

The worker extracts temporary mono 16 kHz audio with FFmpeg, transcribes with faster-whisper and diarises with pyannote Community-1 on CPU. Words are assigned to anonymous speaker intervals by temporal overlap. Insufficient or near-equal overlap is explicitly labelled `UNASSIGNED` or `AMBIGUOUS`. Speaker IDs such as `SPK_<interview>_01` are anonymous and interview-scoped; they are not the person's identity.

### Audio outputs

`data/processed/audio/<interview_id>/` contains:

- `transcript_words.csv` — ASR words, word timestamps, ASR probability and current assigned speaker code/status.
- `transcription_segments.csv` — raw ASR phrase segments and timestamps.
- `transcript_turns.csv` — grouped turns for human editing/review.
- `transcript_turns_asr_original.csv` — preserved unedited ASR turns for WER pilot comparison.
- `diarization_turns.csv` — anonymous speaker activity intervals.
- `speaker_label_map.csv` — raw diarisation labels mapped to interview-scoped pseudonyms.
- `audio_processing_metadata.json` — model, language, processing interval, duration, counts and warnings.
- `liwc` is not part of the audio worker; it is processed in the separate LIWC stage.

Review every transcript and speaker assignment. Pay particular attention to overlapping speech, off-microphone voices, accents, code-switching, names, dates, numbers and domain-specific terms. Do not assume ASR phrase turns are final statements or atomic factual claims.

## 4. Import selected ASR turns as statement drafts

In the audio workspace, select only relevant speech turns and import them into the project statement file. New records are created as `label=indeterminate`, `annotation_status=pending` and `include_for_training=false`. This is deliberate: transcription and diarisation do not determine evidence status.

Review the resulting statement rows in **Interview Workspace**. Correct text and timestamps, map the anonymous voice code to the approved project speaker pseudonym only after human review, split compound statements into atomic claims where needed, and enter evidence/annotation data independently. Do not change the raw ASR archive.

## 5. Generate and review within-video face/speaker candidates

In **Audio & Speaker Analysis**, run face-track analysis. Default time bounds are the audio-processing interval. Select a low sample rate initially (e.g. 2–4 frames per second) and review the generated contact sheet.

The app detects visible faces with Py-Feat, assigns short-lived `FACE_###` track IDs by bounding-box continuity within this one video, derives AU25/AU26 mouth/jaw movement, and ranks the possible association between each track and anonymous diarised speaker. Overlapped speech and insufficient samples are not scored. The association score is an exploratory correlation/ranking statistic, not a calibrated probability. It is not a validated active-speaker neural network and it does not recognise anyone by name or across recordings.

Inspect each candidate and set its status to `confirmed`, `rejected` or `pending`, adding reviewer notes. Confirm only when the audiovisual evidence is clear. Off-screen speech, camera cuts, multiple visible people, overlap, occlusion and ambiguity should remain unmatched. Only human-confirmed face/voice links may be used for speaker-specific AU aggregation.

## 6. Extract facial Action Unit features

For confirmed face tracks, run statement-level AU aggregation. The video pipeline samples frames within each statement segment, requires valid face detections and complete configured AU values, excludes no-face placeholders and multiple-face frames, and applies the minimum valid-frame-fraction threshold. Failed/low-quality statements retain missing values rather than zeroes.

Inspect `data/processed/au_extraction_audit.csv`, including sampled, decoded, valid, no-face, multiple-face and invalid-AU counts, interval bounds and quality status. Py-Feat estimates are not equivalent to human-coded FACS observations. For a measurement-validation pilot, independently code sampled frames/statement summaries using trained human FACS coders and assess inter-rater and automated-vs-reference agreement.

## 7. Run LIWC-22 within the application, when your separate licence permits

The Interview Workspace has an optional **Run LIWC-22 directly from this application** workflow. It prepares a batch CSV with statement ID plus exact transcript text, creates a key map including speaker ID and transcript SHA-256, invokes the official `LIWC-22-cli` in `wc` mode and saves output/log/run metadata. The application does not contain LIWC code, scoring rules or dictionaries.

For the CLI, install the official product/companion, start LIWC-22 desktop or its licence-validation application as required by the vendor, confirm the licensed dictionary/language and enter the executable path if it is not on PATH. The vendor documents CLI availability for academic users and requires the desktop or licence-validation app to be running before the CLI call. Confirm that the exact licence covers the project: the vendor describes academic licences as for purely academic university research and excludes certain work in conjunction with other entities. For University of Ibadan/NISER work, obtain confirmation from the vendor before invoking the academic licence.

If your licensed product does not provide the CLI, use the transcript export and manually process with the authorised LIWC desktop product; then import its CSV. In either case map all configured categories explicitly. Import uses IDs, not row order. It checks the current transcript against the SHA-256 key. Partial-batch provenance is merged by statement ID; an unkeyed replacement import removes the old hash for affected statements so stale provenance cannot appear valid.

## 8. Inspect integrated features

The app aligns AUs and LIWC by unique `statement_id` and `speaker_id`. It does not fill missing features with zero. Review the statement-level feature table and coverage. The following checks should be satisfied before a statement proceeds to modelling: correct transcript, timestamps, speaker, confirmed face/voice link where facial features are present, AU quality, LIWC category coverage, and matching transcript hash.

## 9. Conduct the pilot validation

Open **Pilot Validation** and choose the same interview. The per-statement report displays ASR coverage, speaker/time agreement, ASR WER diagnostic, audio interval, AU sampled and valid frames, AU coverage/status, LIWC coverage, transcript-hash status and human-confirmed face/voice link.

You can upload independent reference files:

- transcript reference: `statement_id,reference_transcript` for WER;
- diarisation reference: `start_seconds,end_seconds,speaker_id` for approximate DER (same original-video timebase);
- face link reference: `speaker_id,reference_face_track_id`, using `OFF_SCREEN`, `NO_VISIBLE_FACE` or `AMBIGUOUS` when no unique visible face is independently identifiable;
- AU reference: `statement_id,speaker_id,AU01,...` with one row per statement and human-coded values. Correlation is reported where data vary; MAE/RMSE are only calculated if the researcher explicitly confirms commensurable numeric scales.

The app also offers a human review checklist for transcript, boundaries, diarisation, face/voice link, AU alignment and LIWC alignment. Use an independent reviewer. The built-in DER is an approximate grid-based diagnostic and excludes overlap; use a fully specified metric implementation and protocol for thesis results.

Predefine pilot acceptance thresholds before inspecting results. A successful app run does not equal validated measurement. Report failure, abstention and exclusions.

## 10. Train and explore predictions

Only adjudicated, evidence-referenced and explicitly selected `verified_truth`/`verified_falsehood` statements enter current binary training. `indeterminate` rows stay in the project but are excluded from binary supervised fitting. Training compares facial-only, linguistic-only and combined features using speaker-grouped evaluation.

In **Research Prediction**, select a trained model and a statement. The application retrieves stored feature values and reports an exploratory score. It does not infer intent or establish a fact. No output is suitable for a consequential decision.

## 11. Pilot-first checklist

- [ ] Source rights and ethics approval cover audio/video, ASR, diarisation, facial analysis and audiovisual linkage.
- [ ] The original video/audio time base has been checked.
- [ ] The transcript has been corrected against the recording.
- [ ] Diarised turns have been independently reviewed; ambiguous speech is marked accordingly.
- [ ] Speech turns have been reviewed/split into the correct statement/claim boundaries.
- [ ] Anonymous speaker IDs have been mapped to project pseudonyms through a documented human review.
- [ ] Face-track candidate pairs have independent visual review; off-screen/ambiguous cases remain unmatched.
- [ ] AU feature validity and the human-coded AU reference protocol are approved.
- [ ] LIWC version/dictionary/language/licence and transcript-hash provenance are verified.
- [ ] Pilot reference WER/DER/face/AU comparisons have been reported with sample coverage and exclusions.
- [ ] Acceptance thresholds were specified before examining metrics.

## 12. Known limitations

- Real-world ASR and pyannote inference have not been run on the researcher's target Windows device in the build environment.
- Nigerian English, accents, code-switching, Yoruba or other language recognition must be evaluated on the actual pilot; LIWC requires a matching licensed dictionary/language.
- Diarisation and face-track association are uncertain in overlap, off-screen speech, camera cuts and crowded scenes.
- Current face-speaker ranking is a mouth-motion synchrony heuristic and requires human confirmation.
- Automated AU values require independent construct/measurement validation against human references; they are not certified FACS coding.
- The app is localhost-only and does not include authenticated researcher accounts or role-based access.
- The application cannot verify that ethics, consent, copyright, licence or data-protection conditions have actually been satisfied.


## Optional EfficientNet-B0 visual feature stage (v0.5.0)
1. Install CPU dependencies with `INSTALL_EFFICIENTNET_CPU.bat`.
2. Restart the application and open the registered interview.
3. Confirm audiovisual processing rights/ethics clearance and inspect the relevant statement interval.
4. In **Extract optional EfficientNet-B0 visual embeddings**, begin with 1 frame/second and short statement intervals.
5. Review the saved frame count/status. Features are stored separately in `efficientnet_features.csv` and merged into `features.csv`.
6. Train the EfficientNet-only and combined variants and compare them using the same speaker-grouped evaluation design.

The current implementation uses sampled full frames rather than guaranteed face crops. Report this limitation explicitly; it may encode scene/background context. The pretrained network is frozen and is not fine-tuned on the study data.
