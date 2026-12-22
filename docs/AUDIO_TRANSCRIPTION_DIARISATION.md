# Local speech transcription and speaker diarisation

## Purpose

This optional workflow creates a timestamped transcript hypothesis and anonymous speaker-turn labels from a local interview video using the local audio worker. It is a transcription/diarisation aid, not a final statement annotation system. Researchers must correct the transcript, verify time boundaries, map speaker codes to the approved study pseudonyms, and identify atomic factual claims before adjudicating evidence.

## Local components

- **FFmpeg**: extracts a temporary mono 16 kHz WAV from the selected interview video. The temporary WAV is removed when the worker exits.
- **faster-whisper**: performs local speech recognition. The CPU installation uses CTranslate2 with INT8 computation.
- **pyannote.audio Community-1**: estimates anonymous speaker turns. The pipeline is run locally on CPU after its model files have been downloaded.
- **Application alignment**: word timestamps are associated with diarisation turns by temporal overlap. Insufficient or ambiguous overlap is marked `UNASSIGNED` or `AMBIGUOUS`, not forced to a speaker.

## Install on Windows

1. Install FFmpeg for Windows and make sure `ffmpeg.exe` is on PATH. Close and reopen the terminal after changing PATH.
2. Run `INSTALL_AUDIO_CPU.bat` from the project root. This creates `.audio_venv` separate from the core `.venv` and installs CPU PyTorch, faster-whisper and pyannote.audio.
3. Before diarisation, create a Hugging Face account, accept the access conditions for `pyannote/speaker-diarization-community-1`, and create a read token. Use the token only in the application password field. It is passed to the worker process through its environment and is not written to project files.
4. The first use downloads/caches ASR and diarisation model files. A network connection is needed for first-time model access. After caching, local inference can run without sending recordings to an external inference service.

Official references:
- faster-whisper: <https://github.com/SYSTRAN/faster-whisper>
- pyannote Community-1: <https://huggingface.co/pyannote/speaker-diarization-community-1>

## Recommended pilot run

For the 16 GB RAM, CPU-first computer:

1. Select one approved pilot interview.
2. Start with the `base` Whisper model and a 1–2 minute excerpt.
3. Use a supported language code where known; use `auto` only when language identification is appropriate. LIWC analysis still requires a compatible licensed dictionary for the language.
4. Run transcription and diarisation. Try a larger ASR model only after checking time, memory and transcript quality.
5. Review every word/turn against the audio. Pay special attention to overlapping speech, accents, Nigerian English, code-switching, names, numbers, dates and domain-specific words.
6. Correct words and time boundaries. Map `SPK_<interview>_NN` anonymous voice labels to the project's approved pseudonymous speaker ID only after human review.
7. Import only selected turns as draft statement segments. A speech turn is not necessarily an atomic factual claim.

The application stores all timestamps on the original video timeline, even when an excerpt is processed. The actual excerpt start and end are retained in processing metadata and are used to restrict subsequent face/speaker candidate analysis and pilot diarisation comparisons.

## Outputs

```text
data/processed/audio/<interview_id>/
    transcript_words.csv
    transcription_segments.csv
    transcript_turns.csv                  # human-editable review version
    transcript_turns_asr_original.csv     # unedited ASR hypothesis for pilot WER
    diarization_turns.csv
    speaker_label_map.csv
    audio_processing_metadata.json
```

## Interpretation and limitations

- ASR is a machine-generated transcript hypothesis. Human correction is required.
- Diarisation groups voice segments; it does not identify a person by name or link a person across interviews.
- Word-to-speaker assignment is temporal and can be ambiguous during overlapping speech.
- diarisation labels may change if the model or source recording changes; retain the original label map and processing metadata.
- The audio worker does not determine the evidence status of any statement. ASR word/speech turns can be imported only as pending, indeterminate draft statement records; a researcher must correct and split them into statement/claim boundaries, map project pseudonyms and adjudicate evidence independently.
- Voice, transcript and diarisation results are potentially identifiable personal data. Process only under the approved consent/ethics scope and local access controls.
