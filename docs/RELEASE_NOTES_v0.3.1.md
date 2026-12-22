# Patch release notes — v0.3.1

## Focus of this update

This patch strengthens the end-to-end interview workflow's facial feature quality gate and refreshes the current application manual.

## Changes

- Py-Feat no-face placeholder rows are no longer counted as valid single-face frames.
- Each accepted frame must have a positive face score, finite bounding-box coordinates, positive width/height and complete configured AU measurements.
- The extraction audit now records no-face frames and incomplete-AU frames in addition to multiple-face frames.
- Added tests for a no-face placeholder row and a valid-face row with complete AU measurements.
- Replaced the old v0.2.1 manual as the authoritative current guide with a consolidated v0.3.1 manual. Historical documentation is clearly labelled as legacy.

## Verification

- Python compilation passed.
- 20 automated tests passed.
- Tests using mocked detector output validate the face-detection quality gates; they do not validate execution of downloaded Py-Feat weights on a real Windows interview video.
- The interactive Streamlit UI and Windows batch installers have not been executed on the user's Windows computer. Complete target-computer verification remains necessary.

## Boundaries

- LIWC remains a separately licensed external application; its genuine CSV export is imported by this package.
- No automatic transcript generation, diarisation or face-to-speaker identity recognition is included.
- The local dashboard does not have in-app authentication or role-based user management. Restrict access through Windows account controls.
- No participant dataset or research results are included.
