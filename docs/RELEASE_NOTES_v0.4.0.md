# Release notes — v0.4.0

## Purpose

This release adds local audio transcription/diarisation, experimental audiovisual face-track candidate association and real-world pilot measurement validation tools to the Windows local research prototype.

## Added

- Local faster-whisper ASR worker with word/segment timestamps and original-transcript preservation for pilot WER.
- Local pyannote Community-1 speaker diarisation with anonymous interview-specific IDs and temporal word-to-speaker matching.
- Speech turns can be imported as pending/indeterminate draft statements; no evidence label is inferred.
- Experimental within-video face-track candidate ranking using AU25/AU26 temporal mouth/jaw dynamics, with human confirmation workflow. No biometric identity recognition or cross-video matching.
- Candidate association, diarisation and reference checks constrained to the audio excerpt's actual source-video time window.
- Pilot WER, approximate DER, face-reference agreement, AU-human-reference comparison and human checklist.
- LIWC direct CLI invocation through official `LIWC-22-cli` when the user's separate licence and running licence-validation app permit it; manual licensed CSV import remains.
- Statement transcript SHA-256 provenance merged correctly across partial LIWC imports. Unkeyed replacement results invalidate old hashes for affected statements.

## Fixed / strengthened

- Provenance merge prevents partial LIWC imports from discarding hashes for previously imported statements.
- Provenance for unkeyed imported rows is invalidated so old transcript hashes cannot falsely verify new LIWC output.
- Audio excerpt timestamps remain on original-video time base and are applied consistently to face-speaker matching and pilot DER.
- Pilot WER uses the original uncorrected ASR hypothesis, not later human edits.
- Off-screen, ambiguous and non-visible face cases can be explicitly represented in independent reference files and evaluated as abstention cases.
- AU reference comparison checks statement/speaker IDs and only computes MAE/RMSE when the researcher confirms comparable scales.

## Verification

- Python compilation passed in the build environment.
- 37 automated tests passed. Tests include mocked face detector outputs, excerpt time offsets, speaker overlap assignment, interval clipping, face-reference comparison, AU-reference comparison, LIWC CLI argument handling and transcript-hash provenance merging.
- Tests do not substitute for running Py-Feat, faster-whisper, pyannote or the official LIWC CLI on real recordings on the target Windows computer.
- No real participant video or transcript was supplied; no real-world performance statistic or research conclusion is claimed.

## Boundaries

- Face-to-speaker association is a CPU-friendly mouth-motion/diarisation correlation heuristic, not a validated active-speaker neural network. Every proposed link requires independent human review.
- ASR and diarisation require transcript/speaker manual correction and pilot validation; speaker IDs are anonymous and clip-specific.
- LIWC is proprietary/separately licensed. Verify academic eligibility for the University of Ibadan/NISER project.
- The app remains local-only prototype without in-app user authentication, role-based access or full tamper-evident audit log.
- No result may be used for consequential assessment of an individual.
