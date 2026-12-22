"""Optional adapter for the official, separately licensed LIWC-22 academic CLI.

This module never implements LIWC scoring. It prepares a statement-ID keyed CSV,
invokes the user's own LIWC-22 CLI installation, and preserves the returned output
for the existing strict LIWC import/mapping workflow.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import shutil
import subprocess
from typing import Mapping
import hashlib

import pandas as pd


class LIWCCLIError(RuntimeError):
    """Raised when the official LIWC-22 CLI cannot be located or run safely."""


def find_liwc_cli(explicit_path: str | Path | None = None) -> str:
    """Resolve the official LIWC-22 CLI from an explicit path, env var, or PATH."""
    candidates = []
    if explicit_path and str(explicit_path).strip():
        candidates.append(str(explicit_path).strip().strip('"'))
    env_path = os.environ.get("LIWC22_CLI_PATH", "").strip().strip('"')
    if env_path:
        candidates.append(env_path)
    for name in ("LIWC-22-cli", "LIWC-22-cli.exe", "LIWC-22-cli.bat"):
        resolved = shutil.which(name)
        if resolved:
            candidates.append(resolved)
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return str(path.resolve())
        found = shutil.which(candidate)
        if found:
            return found
    raise LIWCCLIError(
        "Could not locate LIWC-22-cli. This optional integration requires an eligible LIWC-22 academic licence "
        "and the official CLI installed with LIWC-22. Enter the executable path or add it to Windows PATH."
    )


def prepare_liwc22_batch(statements: pd.DataFrame, output_dir: str | Path) -> tuple[Path, Path]:
    """Write one CSV row per statement and the ID/speaker/transcript-hash key map."""
    required = {"statement_id", "speaker_id", "transcript"}
    missing = required - set(statements.columns)
    if missing:
        raise LIWCCLIError(f"Statement table is missing required columns: {sorted(missing)}")
    frame = statements[["statement_id", "speaker_id", "transcript"]].copy()
    frame["statement_id"] = frame.statement_id.astype(str).str.strip()
    frame["speaker_id"] = frame.speaker_id.astype(str).str.strip()
    frame["transcript"] = frame.transcript.astype(str)
    if frame.statement_id.eq("").any() or frame.statement_id.duplicated().any():
        raise LIWCCLIError("Each exported statement must have one non-empty, unique statement_id.")
    if frame.speaker_id.eq("").any() or frame.transcript.str.strip().eq("").any():
        raise LIWCCLIError("Each LIWC input requires a speaker_id and non-empty transcript.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_path = out_dir / "liwc22_input.csv"
    key_path = out_dir / "liwc_key_map.csv"
    # Keep IDs in column 1 and verbatim transcript text in column 2, matching
    # the official LIWC-22 CLI --row-id-indices/--column-indices interface.
    pd.DataFrame({"statement_id": frame.statement_id, "text": frame.transcript}).to_csv(input_path, index=False, encoding="utf-8-sig")
    key = pd.DataFrame({
        "liwc_record_id": frame.statement_id,
        "statement_id": frame.statement_id,
        "speaker_id": frame.speaker_id,
        "transcript_sha256": frame.transcript.map(lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest()),
    })
    key.to_csv(key_path, index=False)
    return input_path, key_path


def run_liwc22_cli(
    input_csv: str | Path,
    output_csv: str | Path,
    *,
    executable: str | Path | None = None,
    dictionary: str | None = None,
    timeout_seconds: int = 1800,
) -> tuple[Path, dict]:
    """Run official LIWC-22 `wc` mode using the user's activated academic CLI.

    LIWC-22 documentation requires either its desktop application or its
    license-validation application to be running before the CLI call.
    """
    source = Path(input_csv)
    target = Path(output_csv)
    if not source.is_file():
        raise LIWCCLIError(f"LIWC-22 input CSV does not exist: {source}")
    if timeout_seconds < 10:
        raise LIWCCLIError("The LIWC timeout must be at least 10 seconds.")
    cli = find_liwc_cli(executable)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)

    command = [
        cli, "--mode", "wc", "--input", str(source.resolve()),
        "--row-id-indices", "1", "--column-indices", "2",
        "--output", str(target.resolve()),
    ]
    if dictionary and dictionary.strip():
        command.extend(["--dictionary", dictionary.strip()])

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=int(timeout_seconds),
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise LIWCCLIError(
            f"LIWC-22 did not finish within {timeout_seconds} seconds. The run was stopped; check the input size and licence service."
        ) from exc
    except OSError as exc:
        raise LIWCCLIError(f"Could not start LIWC-22 CLI: {exc}") from exc

    log_dir = target.parent
    (log_dir / "liwc22_cli_stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
    (log_dir / "liwc22_cli_stderr.txt").write_text(completed.stderr or "", encoding="utf-8")
    if completed.returncode != 0:
        raise LIWCCLIError(
            f"LIWC-22 CLI exited with code {completed.returncode}. Review {log_dir / 'liwc22_cli_stderr.txt'} "
            "and confirm that the LIWC-22 desktop app or licence validation service is open and activated."
        )
    if not target.is_file() or target.stat().st_size == 0:
        raise LIWCCLIError(
            "LIWC-22 CLI reported completion but did not create a non-empty output CSV. "
            "Check the CLI output/logs and confirm the selected analysis mode supports the input."
        )
    try:
        output = pd.read_csv(target, dtype=str)
    except Exception as exc:
        raise LIWCCLIError(f"LIWC-22 output is not a readable CSV: {exc}") from exc
    if output.empty:
        raise LIWCCLIError("LIWC-22 output CSV contains no data rows.")

    input_frame = pd.read_csv(source, dtype=str)
    metadata = {
        "product": "LIWC-22",
        "cli_mode": "wc",
        "cli_executable": cli,
        "dictionary_argument": dictionary.strip() if dictionary and dictionary.strip() else "LIWC-22 installed default",
        "input_csv": str(source.resolve()),
        "output_csv": str(target.resolve()),
        "input_rows": int(len(input_frame)),
        "output_rows": int(len(output)),
        "output_columns": list(output.columns),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "license_validation": "The CLI was invoked by the user; this application does not independently validate licence entitlement.",
        "command_arguments": command[1:],
        "notes": [
            "This is the official LIWC-22 CLI; the application does not implement LIWC scoring or package LIWC dictionaries.",
            "The LIWC-22 desktop application or licence validation application must be active as required by the vendor.",
            "Output rows must be joined using the retained statement ID, not row order.",
            "Confirm the dictionary, language and analysis mode before including the scores in research results.",
        ],
    }
    (target.parent / "liwc22_cli_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return target, metadata
