# Optional Py-Feat / CPU Video Features

## CPU-first installation

The Windows installer `INSTALL_VIDEO_CPU.bat` installs:

- CPU-only PyTorch wheels from the official PyTorch CPU package index;
- the current `py-feat` package from PyPI.

It then checks that `torch` and `feat.Detectorv2` can be imported. It does not configure CUDA and does not download pretrained weights during installation. The extractor explicitly constructs `Detectorv2(device="cpu", identity_model=None)`.

Py-Feat documents Python 3.11+ and has tested 3.11, 3.12 and 3.13. It supports CPU and NVIDIA CUDA; its current documented `Detectorv2` uses `.detect(..., data_type="image")`. The application uses this current interface instead of the removed legacy `Detector` / `detect_image()` interface.

## First extraction

The first actual extraction may download pretrained model weights from the official Py-Feat model repository. These are cached locally for subsequent runs. Use a small, properly cleared pilot first. The current implementation samples frames, sends them to Detectorv2 in batch size 1, and retains only frames with exactly one detected face. It does not perform face recognition or identify which person is speaking. When zero or multiple faces are detected, the frame is not assigned to the statement speaker.

The Interview Workspace requires a researcher to mark `face_speaker_reviewed` for each segment before AU extraction. The reviewer must inspect the relevant time interval and have a defensible basis to associate the visible face with the target speaker. This is a manual review declaration, not face recognition or speaker diarisation.

The extractor reports sampled, decoded, multiple-face and accepted frame counts. It applies the configured minimum valid-frame fraction. Segments without manual review or below the quality threshold remain missing, not zero-filled, and their statuses are recorded in `data/processed/au_extraction_audit.csv`.

## Feature schema

The configured AUs are:

`AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15, AU17, AU20, AU23, AU25, AU26`

Py-Feat Detectorv2's documented AU output does not include AU45. This package therefore omits AU45 from its configured feature matrix; it does not substitute AU43. This is an explicit schema change that must be reflected in the protocol and thesis methods before the main study. If AU45 is methodologically essential, choose and validate an appropriate licensed measurement source, and document the feature-source difference rather than silently substituting measurements.

## Licensing and ethical review

Py-Feat code and pretrained weights have separate terms. Current Py-Feat documentation describes separate model and dataset notices, and the Detectorv2 `face_multitask_v2` weight page identifies a non-commercial research restriction. Confirm the exact licence, attribution and redistribution rules for the weight version downloaded, and confirm that the planned institutional research use is permitted. This application does not grant rights to use any third-party model weights.

Obtain institutional ethics approval/waiver and source permissions before processing identifiable interview videos. Do not use the outputs to infer deception, intent, guilt, credibility or character, and do not use them for consequential decisions.

## Official references

- Py-Feat installation: <https://py-feat.org/pages/installation/>
- Py-Feat image detection tutorial and Detectorv2 output schema: <https://py-feat.org/basic_tutorials/Detecting_Images/>
- Py-Feat model register and model-weight notices: <https://py-feat.org/pages/models/>
- PyTorch local installation selector: <https://pytorch.org/get-started/locally/>
