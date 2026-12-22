# Direct LIWC-22 CLI integration

## What this feature does

For researchers with an eligible LIWC-22 academic licence and the official LIWC-22 command-line companion installed, the application can:

1. Export one row per study statement to a UTF-8 CSV with `statement_id` in column 1 and the verbatim transcript in column 2.
2. Create a key map containing the study statement ID, pseudonymous speaker ID and SHA-256 hash of the exact transcript.
3. Invoke the official `LIWC-22-cli` executable using the vendor-documented `wc` mode, `--row-id-indices 1` and `--column-indices 2` options.
4. Save the LIWC output CSV, CLI logs and run metadata locally.
5. Let the researcher map output columns to the study's pre-specified LIWC variables, validate the statement ID and speaker ID mapping, and import the measures into the normal feature pipeline.

The application does not contain LIWC source code, dictionaries or scoring rules. It invokes the separate LIWC product under the user's own licence.

## Eligibility and licence requirements

The vendor currently states that the LIWC-22 CLI is available to academic users. The vendor also states that, before a CLI call, either the LIWC-22 desktop application or the LIWC-22 licence-validation application must be running. The licence validation application is available in later LIWC-22 releases and supports headless environments. Confirm the exact rights attached to the institution's licence, including whether the project conducted in conjunction with NISER is covered.

Official vendor instructions: <https://www.liwc.app/help/cli>

## Windows setup

1. Install the official LIWC-22 desktop product and academic CLI using the vendor's installer.
2. Start LIWC-22 desktop or its licence-validation service and verify the academic licence.
3. Open a new Command Prompt and try `LIWC-22-cli --help` to confirm that the CLI is on PATH.
4. If it is not on PATH, copy the full path to the executable and enter it in the application's **LIWC-22 CLI executable path** field.
5. In the application, open Interview workspace and select the relevant interview.
6. Confirm that all transcript rows are final for this LIWC run. Click **Prepare transcripts and run LIWC-22 CLI**.
7. Review the output preview and select the column containing the retained statement ID.
8. Map each canonical research variable to the corresponding output category. Confirm that mappings reflect the actual licensed dictionary/language and the approved research protocol.
9. Record the LIWC product version, dictionary and analysis settings; select **Validate and import LIWC-22 CLI results**.

## Command issued by the application

The application uses the official documented pattern (illustrative executable path omitted):

```powershell
LIWC-22-cli --mode wc --input "liwc22_input.csv" --row-id-indices 1 --column-indices 2 --output "liwc22_output.csv"
```

If a dictionary argument is entered, the application adds `--dictionary <value>`. Leaving it empty uses the installed default. The researcher must verify and document that dictionary choice.

## ID, transcript and provenance safeguards

- The application joins output using the retained ID column and the key map. It never relies on row order.
- Every statement ID must be unique and have a non-empty speaker ID and transcript.
- The import path checks the exported transcript hash against the current statement transcript. A transcript edit after the CLI run blocks import until LIWC is run again.
- Speaker IDs in the key map must still match the current project manifest.
- Missing LIWC categories, non-numeric values, duplicate records or unmatched IDs are rejected; missing values are never filled with zero.
- The researcher must record the actual LIWC version, dictionary and settings. The app cannot independently prove licence entitlement, dictionary identity or research suitability.

## Fallback for other licensed LIWC releases

If the user's licensed product does not supply the LIWC-22 academic CLI, use the existing transcript `.txt` export and the manual LIWC desktop CSV import workflow. This preserves support for other licensed LIWC versions without guessing their automation APIs.

## Files created

```text
data/processed/liwc_cli/<interview_id>/
    liwc22_input.csv
    liwc_key_map.csv
    liwc22_output.csv
    liwc22_cli_stdout.txt
    liwc22_cli_stderr.txt
    liwc22_cli_run_metadata.json
```

All files are stored in the local project folder. Treat transcripts and the resulting linguistic data as research data requiring the approved access, retention and backup controls.


## Partial-batch import provenance

When only some statement rows are imported in a later batch, the application merges new transcript-hash records with the existing interview provenance file. It replaces only the statement IDs included in the import. If a replacement export lacks an ID/hash key, earlier hashes are removed for the affected rows instead of being retained as if they described the new LIWC data. Pilot Validation reports such rows as not independently verifiable.

The official LIWC-22 CLI companion and required active desktop/licence-validation application are described by the vendor at <https://liwc.app/help/cli>. Check the exact current product documentation for the CLI build installed on the research computer.
