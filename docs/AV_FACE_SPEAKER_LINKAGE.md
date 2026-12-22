# Within-video face-to-speaker candidate association

## Purpose and boundary

This module automatically ranks candidate correspondences between a visible face track and an anonymous diarised voice **within the same video**. It does not perform facial identity recognition, create identity embeddings, recognise names, or link people across videos.

## Current method

1. Sample video frames from a user-selected interval.
2. Use Py-Feat Detectorv2 to detect face bounding boxes and estimate configured AU values.
3. Track visible faces across neighbouring sampled frames using bounding-box Intersection over Union (IoU). Track IDs such as `FACE_001` are temporary and local to this video analysis run.
4. Estimate a temporal mouth/jaw movement proxy from successive AU25/AU26 values per face track.
5. Compare the mouth/jaw movement time series with the anonymous speaker diarisation activity. Overlapping voice activity and insufficient positive/negative samples are excluded from scoring.
6. Rank speaker/face-track pairs using a Pearson correlation. The score is an exploratory association statistic, not a probability, not a calibrated confidence and not proof of who is speaking.
7. Require a researcher to inspect the video/contact sheet and confirm, reject or leave each pair pending.
8. Only human-confirmed face-track mappings are used for the speaker-specific AU aggregation workflow.

## Recommended settings for the 16 GB CPU computer

- Start with a 30–60 second excerpt.
- Use 2–4 video samples per second initially.
- Process additional intervals only after the first run is stable.
- Avoid using candidate mappings in multi-speaker overlap, off-screen speech, rapid camera cuts, low light, occlusion or scenes with several visible people unless the visual correspondence is independently clear.

## Outputs

```text
data/processed/audiovisual/<interview_id>/
    face_track_samples.csv
    sampled_video_frames.csv
    face_track_contact_sheet.jpg
    face_tracking_metadata.json
    face_speaker_candidates.csv
    face_speaker_review.csv
```

The contact sheet contains identifiable facial imagery and must be protected as research data.

## Validation and limitations

The current implementation is an experimental synchrony heuristic, not a pretrained active-speaker detection model. Mouth movements can occur while a person is not speaking; a speaker may be off-screen; a visible face may react to another speaker; and head motion, facial detector noise or camera changes can affect AU measurements. The heuristic must not be described as validated active-speaker recognition. All mappings require human confirmation and must be independently checked on a pilot sample.

The pilot workspace can compare the top-ranked candidate with independently annotated reference face tracks. Do not use top-ranked candidate agreement as a result until a sufficiently sized, independently coded validation sample is available.


## Pilot validation integration

The face-speaker analysis uses the actual source interval stored in `audio_processing_metadata.json`. Frames and speech intervals outside that range are excluded from candidate scoring. The Pilot Validation tab accepts an independent reference CSV (`speaker_id,reference_face_track_id`) and reports visible-face top-1 candidate agreement, candidate coverage and abstention on off-screen/ambiguous references. References must be created independently by a human reviewer; candidate rankings must not be used to generate their own ground truth.

This remains a transparent CPU-friendly baseline. It is not an end-to-end trained active-speaker recognition model. Any future neural active-speaker model must be introduced as a separately versioned method, benchmarked on a held-out pilot and verified for local CPU/GPU and licensing compatibility before use.
