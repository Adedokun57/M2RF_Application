# Release notes — v0.8.2 Institutional UI redesign

## Scope
This release redesigns the Streamlit presentation layer across the complete M2RF application. The institutional visual system uses Inter (with system-font fallbacks), a navy/blue/neutral palette, consistent spacing, restrained borders, clearer hierarchy, responsive layout adjustments, and a user-selectable Light/Dark appearance.

## Preserved functionality
The redesign does not intentionally alter research logic, data schemas, persistence, processing pipelines, feature extraction, adjudication, reliability calculations, model training, benchmarking, or prediction. The existing three-class primary M2RF workflow and its Truth, Lie and Uncertain outputs remain in place.

## Appearance
- Light and Dark modes are selectable in the sidebar under Display Preferences.
- Inter is loaded from Google Fonts when network access is available; system sans-serif fallbacks are used otherwise.
- The interface includes an institutional research masthead and consistent styling for navigation, forms, metrics, tables, buttons, alerts and panels.

## Validation
Run `python -m compileall -q app.py src scripts tests` and `python -m pytest -q` in the project virtual environment. These checks validate syntax and existing automated tests; they do not establish empirical model validity or performance.
