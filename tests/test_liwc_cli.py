from pathlib import Path
import pandas as pd
import pytest

from src.liwc_cli import (
    prepare_liwc22_batch, run_liwc22_cli, find_liwc_cli, LIWCCLIError,
)


def test_prepare_liwc22_batch_preserves_transcripts_and_hashes(tmp_path):
    source = pd.DataFrame([
        {"statement_id": "S001", "speaker_id": "SPK_INT01_01", "transcript": "This is the exact transcript, including stop words."},
        {"statement_id": "S002", "speaker_id": "SPK_INT01_02", "transcript": "Another complete sentence."},
    ])
    input_path, key_path = prepare_liwc22_batch(source, tmp_path)
    inp = pd.read_csv(input_path, dtype=str)
    key = pd.read_csv(key_path, dtype=str)
    assert inp.columns.tolist() == ["statement_id", "text"]
    assert inp.loc[0, "text"] == source.loc[0, "transcript"]
    assert key.statement_id.tolist() == ["S001", "S002"]
    assert key.transcript_sha256.str.len().eq(64).all()


def test_prepare_liwc22_batch_rejects_empty_transcripts(tmp_path):
    source = pd.DataFrame([{"statement_id": "S001", "speaker_id": "P001", "transcript": "  "}])
    with pytest.raises(LIWCCLIError, match="non-empty transcript"):
        prepare_liwc22_batch(source, tmp_path)


def test_find_liwc_cli_requires_installed_official_executable(tmp_path):
    with pytest.raises(LIWCCLIError, match="LIWC-22-cli"):
        find_liwc_cli(tmp_path / "missing.exe")


def test_run_liwc_cli_uses_safe_args_and_checks_output(monkeypatch, tmp_path):
    source = tmp_path / "input.csv"
    pd.DataFrame({"statement_id": ["S001"], "text": ["A transcript."]}).to_csv(source, index=False)
    target = tmp_path / "output.csv"
    monkeypatch.setattr("src.liwc_cli.find_liwc_cli", lambda explicit=None: "LIWC-22-cli")

    def fake_run(command, **kwargs):
        assert command[0] == "LIWC-22-cli"
        assert command[1:4] == ["--mode", "wc", "--input"]
        assert "--row-id-indices" in command and "--column-indices" in command
        assert kwargs["shell"] is False
        pd.DataFrame({"statement_id": ["S001"], "negemo": [1.5]}).to_csv(target, index=False)
        class Completed:
            returncode = 0
            stdout = "Done"
            stderr = ""
        return Completed()

    monkeypatch.setattr("src.liwc_cli.subprocess.run", fake_run)
    output, metadata = run_liwc22_cli(source, target, dictionary="LIWC22")
    assert output.exists()
    assert metadata["input_rows"] == 1
    assert metadata["output_rows"] == 1
    assert metadata["dictionary_argument"] == "LIWC22"
    assert (tmp_path / "liwc22_cli_run_metadata.json").exists()


def test_run_liwc_cli_fails_on_nonzero_exit(monkeypatch, tmp_path):
    source = tmp_path / "input.csv"
    pd.DataFrame({"statement_id": ["S001"], "text": ["A transcript."]}).to_csv(source, index=False)
    target = tmp_path / "output.csv"
    monkeypatch.setattr("src.liwc_cli.find_liwc_cli", lambda explicit=None: "LIWC-22-cli")
    class Completed:
        returncode = 1
        stdout = ""
        stderr = "licence not active"
    monkeypatch.setattr("src.liwc_cli.subprocess.run", lambda *a, **k: Completed())
    with pytest.raises(LIWCCLIError, match="exited with code 1"):
        run_liwc22_cli(source, target)
