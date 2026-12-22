"""Pilot validation and cross-modal alignment checks for an interview workspace."""
from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from .project import PROCESSED, statements_for_interview
from .schema import load_config


def _as_int(value, default: int = 0) -> int:
    try:
        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        return int(numeric) if pd.notna(numeric) else int(default)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _tokens(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.findall(r"[\w']+", value, flags=re.UNICODE)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute WER using standard word-level Levenshtein distance."""
    ref, hyp = _tokens(reference), _tokens(hypothesis)
    if not ref:
        return float("nan") if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            substitution = previous[j - 1] + (ref_word != hyp_word)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1] / len(ref)


def _interval_union_overlap(start: float, end: float, intervals: list[tuple[float, float]]) -> float:
    clipped = []
    for left, right in intervals:
        left, right = max(start, left), min(end, right)
        if right > left:
            clipped.append((left, right))
    if not clipped:
        return 0.0
    clipped.sort()
    total = 0.0
    cur_start, cur_end = clipped[0]
    for left, right in clipped[1:]:
        if left <= cur_end:
            cur_end = max(cur_end, right)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = left, right
    return total + cur_end - cur_start


def build_pilot_alignment_report(interview_id: str) -> pd.DataFrame:
    """Build per-statement transcript/diarisation/AU/LIWC/face-link coverage."""
    cfg = load_config()
    statements = statements_for_interview(interview_id)
    if statements.empty:
        return pd.DataFrame()
    feature_path = PROCESSED / "features.csv"
    features = pd.read_csv(feature_path, dtype={"statement_id": str, "speaker_id": str}) if feature_path.exists() else pd.DataFrame()
    audio_dir = PROCESSED / "audio" / str(interview_id)
    # Original ASR text is retained separately so human corrections do not
    # make WER appear artificially better. Current turns are used for reviewed
    # speaker assignments and corrected boundaries.
    original_turns_path = audio_dir / "transcript_turns_asr_original.csv"
    asr_turns_path = original_turns_path if original_turns_path.exists() else audio_dir / "transcript_turns.csv"
    asr_turns = pd.read_csv(asr_turns_path) if asr_turns_path.exists() else pd.DataFrame()
    reviewed_turns_path = audio_dir / "transcript_turns.csv"
    reviewed_turns = pd.read_csv(reviewed_turns_path) if reviewed_turns_path.exists() else pd.DataFrame()
    audio_meta_path = audio_dir / "audio_processing_metadata.json"
    audio_meta = {}
    if audio_meta_path.exists():
        try:
            import json
            audio_meta = json.loads(audio_meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            audio_meta = {}
    interval_start = float(audio_meta.get("source_interval_start_seconds", 0.0) or 0.0)
    interval_end = audio_meta.get("source_interval_end_seconds")
    if interval_end is None:
        audio_duration = float(audio_meta.get("transcription", {}).get("duration_seconds", 0.0) or 0.0)
        interval_end = interval_start + audio_duration if audio_duration > 0 else None
    interval_end = float(interval_end) if interval_end is not None else None
    if interval_end is not None and audio_meta.get("transcription", {}).get("duration_seconds"):
        actual_end = interval_start + float(audio_meta["transcription"]["duration_seconds"])
        interval_end = min(interval_end, actual_end)
    av_dir = PROCESSED / "audiovisual" / str(interview_id)
    review_path = av_dir / "face_speaker_review.csv"
    face_review = pd.read_csv(review_path, dtype=str).fillna("") if review_path.exists() else pd.DataFrame()
    liwc_key_path = PROCESSED / "liwc_provenance" / f"{interview_id}.csv"
    liwc_key = pd.read_csv(liwc_key_path, dtype=str).fillna("") if liwc_key_path.exists() else pd.DataFrame()

    audit_path = PROCESSED / "au_extraction_audit.csv"
    au_audit = pd.read_csv(audit_path, dtype=str) if audit_path.exists() else pd.DataFrame()
    rows = []
    for statement in statements.to_dict("records"):
        sid, speaker = str(statement["statement_id"]), str(statement["speaker_id"])
        start, end = float(statement["statement_start_seconds"]), float(statement["statement_end_seconds"])
        duration = max(end - start, 0.001)
        overlapping_turns = pd.DataFrame()
        if not asr_turns.empty:
            overlapping_turns = asr_turns.loc[
                (pd.to_numeric(asr_turns.start_seconds, errors="coerce") < end)
                & (pd.to_numeric(asr_turns.end_seconds, errors="coerce") > start)
            ].copy()
        overlap_intervals = [(float(x.start_seconds), float(x.end_seconds)) for x in overlapping_turns.itertuples(index=False)] if not overlapping_turns.empty else []
        asr_coverage = _interval_union_overlap(start, end, overlap_intervals) / duration
        asr_text = " ".join(overlapping_turns.transcript.astype(str).tolist()) if not overlapping_turns.empty else ""
        speaker_turn_source = reviewed_turns if not reviewed_turns.empty else asr_turns
        speaker_overlaps = pd.DataFrame()
        if not speaker_turn_source.empty:
            speaker_overlaps = speaker_turn_source.loc[
                (pd.to_numeric(speaker_turn_source.start_seconds, errors="coerce") < end)
                & (pd.to_numeric(speaker_turn_source.end_seconds, errors="coerce") > start)
            ].copy()
        asr_speaker_ids = set(speaker_overlaps.speaker_id.astype(str)) if not speaker_overlaps.empty and "speaker_id" in speaker_overlaps else set()
        speaker_consistent = speaker in asr_speaker_ids if asr_speaker_ids else False
        assigned_seconds = 0.0
        if not speaker_overlaps.empty and "speaker_id" in speaker_overlaps:
            assigned_seconds = sum(
                _interval_union_overlap(start, end, [(float(x.start_seconds), float(x.end_seconds))])
                for x in speaker_overlaps.loc[speaker_overlaps.speaker_id.astype(str) == speaker].itertuples(index=False)
            )
        speaker_time_agreement = min(1.0, assigned_seconds / duration)
        asr_statement_wer = word_error_rate(str(statement.get("transcript", "")), asr_text) if asr_text.strip() else np.nan

        feature_row = features.loc[features.statement_id.astype(str) == sid] if not features.empty and "statement_id" in features else pd.DataFrame()
        if feature_row.empty:
            au_coverage = 0.0
            liwc_coverage = 0.0
        else:
            au_coverage = float(feature_row[cfg["au_features"]].notna().mean(axis=1).iloc[0]) if set(cfg["au_features"]).issubset(feature_row.columns) else 0.0
            liwc_coverage = float(feature_row[cfg["liwc_features"]].notna().mean(axis=1).iloc[0]) if set(cfg["liwc_features"]).issubset(feature_row.columns) else 0.0
        if not au_audit.empty and "statement_id" in au_audit:
            audit_rows = au_audit.loc[au_audit.statement_id.astype(str) == sid]
            au_status = str(audit_rows.iloc[-1].get("au_extraction_status", "not_run")) if not audit_rows.empty else "not_run"
        else:
            audit_rows = pd.DataFrame()
            au_status = "not_run"
        au_sampled = _as_int(audit_rows.iloc[-1].get("sampled_frame_count", 0)) if not audit_rows.empty else 0
        au_valid = _as_int(audit_rows.iloc[-1].get("valid_frame_count", 0)) if not audit_rows.empty else 0
        au_start = audit_rows.iloc[-1].get("statement_start_seconds", "") if not audit_rows.empty else ""
        au_end = audit_rows.iloc[-1].get("statement_end_seconds", "") if not audit_rows.empty else ""
        liwc_hash_status = "not_verifiable" if liwc_coverage > 0 else "not_imported"
        if not liwc_key.empty and {"statement_id", "transcript_sha256"}.issubset(liwc_key.columns):
            key_rows = liwc_key.loc[liwc_key.statement_id.astype(str) == sid]
            if not key_rows.empty:
                import hashlib
                current_hash = hashlib.sha256(str(statement.get("transcript", "")).encode("utf-8")).hexdigest()
                saved_hashes = set(key_rows.transcript_sha256.astype(str))
                liwc_hash_status = "match" if saved_hashes == {current_hash} else "stale_or_mismatch"
        face_confirmed = False
        if not face_review.empty and {"speaker_id", "review_status"}.issubset(face_review.columns):
            face_confirmed = bool(((face_review.speaker_id.astype(str) == speaker) & (face_review.review_status.astype(str).str.lower() == "confirmed")).any())

        rows.append({
            "statement_id": sid,
            "speaker_id": speaker,
            "start_seconds": start,
            "end_seconds": end,
            "transcript_chars": len(str(statement.get("transcript", ""))),
            "asr_overlapping_turns": len(overlapping_turns),
            "asr_time_coverage": round(asr_coverage, 3),
            "asr_speaker_agreement": speaker_consistent,
            "asr_speaker_time_agreement": round(speaker_time_agreement, 3),
            "asr_statement_wer": round(asr_statement_wer, 4) if pd.notna(asr_statement_wer) else np.nan,
            "asr_hypothesis_for_review": asr_text,
            "audio_interval_start_seconds": interval_start,
            "audio_interval_end_seconds": interval_end if interval_end is not None else np.nan,
            "au_sampled_frames": au_sampled,
            "au_valid_frames": au_valid,
            "au_audit_start_seconds": au_start,
            "au_audit_end_seconds": au_end,
            "au_feature_coverage": round(au_coverage, 3),
            "au_extraction_status": au_status,
            "liwc_feature_coverage": round(liwc_coverage, 3),
            "liwc_transcript_hash_status": liwc_hash_status,
            "confirmed_face_speaker_link": face_confirmed,
            "transcript_for_liwc": str(statement.get("transcript", "")),
        })
    return pd.DataFrame(rows)


def load_pilot_review(interview_id: str, report: pd.DataFrame) -> pd.DataFrame:
    """Load or initialise a statement-level human pilot review checklist."""
    path = PROCESSED / "pilot_validation" / str(interview_id) / "pilot_alignment_review.csv"
    fields = ["transcript_verified", "statement_boundary_verified", "speaker_diarisation_verified", "face_speaker_verified", "au_alignment_verified", "liwc_alignment_verified", "reviewer", "review_notes"]
    if path.exists():
        old = pd.read_csv(path, dtype=str).fillna("")
        if "statement_id" in old:
            base = report[["statement_id", "speaker_id"]].merge(old, on="statement_id", how="left", suffixes=("", "_old"))
            if "speaker_id_old" in base:
                base = base.drop(columns=["speaker_id_old"])
            for col in fields:
                if col not in base:
                    base[col] = "false" if col.endswith("verified") else ""
            return base[["statement_id", "speaker_id"] + fields]
    base = report[["statement_id", "speaker_id"]].copy()
    for col in fields:
        base[col] = "false" if col.endswith("verified") else ""
    return base


def save_pilot_review(interview_id: str, review: pd.DataFrame) -> Path:
    path = PROCESSED / "pilot_validation" / str(interview_id) / "pilot_alignment_review.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = review.copy()
    if "statement_id" not in frame or frame.statement_id.astype(str).duplicated().any():
        raise ValueError("Pilot review must have one unique row per statement_id.")
    for col in ["transcript_verified", "statement_boundary_verified", "speaker_diarisation_verified", "face_speaker_verified", "au_alignment_verified", "liwc_alignment_verified"]:
        if col not in frame:
            frame[col] = False
        frame[col] = frame[col].astype(str).str.lower().isin(["true", "1", "yes"])
    if frame[[c for c in frame.columns if c.endswith("_verified")]].any().any():
        if "reviewer" not in frame or frame.reviewer.astype(str).str.strip().eq("").any():
            raise ValueError("Enter a pseudonymous reviewer code for every statement with a completed validation check.")
    frame.to_csv(path, index=False)
    return path




def compare_au_reference(
    reference: pd.DataFrame,
    extracted: pd.DataFrame,
    au_features: list[str],
    *,
    comparable_scale: bool = False,
) -> tuple[dict, pd.DataFrame]:
    """Compare statement-level automated AU summaries with independent human-coded references.

    The reference file must have one row per statement with statement_id,
    speaker_id and one column per configured AU. Correlation is always reported;
    absolute errors are reported only when the researcher confirms the scales are
    commensurable. This comparison is a pilot diagnostic, not FACS certification.
    """
    from scipy.stats import pearsonr, spearmanr

    required = {"statement_id", "speaker_id", *au_features}
    missing_ref = sorted(required - set(reference.columns))
    missing_auto = sorted({"statement_id", "speaker_id", *au_features} - set(extracted.columns))
    if missing_ref:
        raise ValueError(f"Human AU reference is missing columns: {missing_ref}")
    if missing_auto:
        raise ValueError(f"Extracted AU features are missing columns: {missing_auto}")
    ref = reference[list(required)].copy()
    auto = extracted[["statement_id", "speaker_id", *au_features]].copy()
    for frame in (ref, auto):
        frame["statement_id"] = frame.statement_id.astype(str).str.strip()
        frame["speaker_id"] = frame.speaker_id.astype(str).str.strip()
        if frame.statement_id.eq("").any() or frame.statement_id.duplicated().any():
            raise ValueError("AU reference and extracted data must have one unique, non-empty row per statement_id.")
    merged = ref.merge(auto, on="statement_id", suffixes=("_reference", "_extracted"), how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("No statement IDs in the human AU reference matched extracted AU feature rows.")
    mismatch = merged.loc[merged.speaker_id_reference != merged.speaker_id_extracted, "statement_id"].astype(str).tolist()
    if mismatch:
        raise ValueError(f"Speaker IDs disagree between human AU reference and extracted features for: {mismatch[:10]}")
    rows = []
    for au in au_features:
        ref_values = pd.to_numeric(merged[f"{au}_reference"], errors="coerce")
        auto_values = pd.to_numeric(merged[f"{au}_extracted"], errors="coerce")
        valid = ref_values.notna() & auto_values.notna()
        x = ref_values.loc[valid].to_numpy(dtype=float)
        y = auto_values.loc[valid].to_numpy(dtype=float)
        pearson = float("nan")
        spearman = float("nan")
        if len(x) >= 3 and np.std(x) > 0 and np.std(y) > 0:
            pearson = float(pearsonr(x, y).statistic)
            spearman = float(spearmanr(x, y).statistic)
        row = {
            "AU": au,
            "matched_statements": int(len(x)),
            "pearson_correlation": pearson,
            "spearman_correlation": spearman,
            "reference_missing": int(ref_values.isna().sum()),
            "extracted_missing": int(auto_values.isna().sum()),
            "scale_comparable_confirmed": bool(comparable_scale),
        }
        if comparable_scale and len(x):
            error = y - x
            row["mean_absolute_error"] = float(np.mean(np.abs(error)))
            row["root_mean_squared_error"] = float(np.sqrt(np.mean(error ** 2)))
        rows.append(row)
    metrics = pd.DataFrame(rows)
    summary = {
        "reference_statements": int(len(reference)),
        "matched_statements": int(len(merged)),
        "statement_match_rate": float(len(merged) / len(reference)) if len(reference) else float("nan"),
        "speaker_id_mismatches": int(len(mismatch)),
        "scale_comparable_confirmed": bool(comparable_scale),
        "interpretation": "Association statistics compare automatic outputs with independent human reference values. Absolute errors are included only when the researcher confirms that both use comparable measurement scales. This pilot comparison is not a certification of automated FACS measurement validity.",
    }
    return summary, metrics

def evaluate_face_speaker_reference(reference: pd.DataFrame, candidates: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Compare automatically ranked face-track candidates with independent labels.

    Reference file: one row per diarised speaker in the reviewed clip, with
    speaker_id and reference_face_track_id. Use OFF_SCREEN, NO_VISIBLE_FACE or
    AMBIGUOUS when no unique visible face can be labelled. These references must
    be created independently of the automated candidate ranking.
    """
    required = {"speaker_id", "reference_face_track_id"}
    if not required.issubset(reference.columns):
        raise ValueError(f"Face reference requires columns: {sorted(required)}")
    ref = reference.copy().fillna("")
    ref["speaker_id"] = ref.speaker_id.astype(str).str.strip()
    ref["reference_face_track_id"] = ref.reference_face_track_id.astype(str).str.strip()
    if ref.speaker_id.eq("").any() or ref.speaker_id.duplicated().any():
        raise ValueError("Face reference must contain one unique, non-empty row per speaker_id in the selected clip.")
    if candidates.empty:
        top = pd.DataFrame(columns=["speaker_id", "predicted_face_track_id", "association_score", "candidate_status"])
    else:
        required_candidates = {"speaker_id", "face_track_id", "association_score"}
        if not required_candidates.issubset(candidates.columns):
            raise ValueError(f"Candidate table requires columns: {sorted(required_candidates)}")
        candidate_frame = candidates.copy()
        candidate_frame["association_score"] = pd.to_numeric(candidate_frame.association_score, errors="coerce")
        candidate_frame = candidate_frame.sort_values("association_score", ascending=False, na_position="last")
        top = candidate_frame.drop_duplicates("speaker_id").rename(columns={
            "face_track_id": "predicted_face_track_id"
        })
        keep = ["speaker_id", "predicted_face_track_id", "association_score"]
        if "candidate_status" in top:
            keep.append("candidate_status")
        top = top[keep]
    result = ref.merge(top, on="speaker_id", how="left", validate="one_to_one")
    if "candidate_status" not in result:
        result["candidate_status"] = "no_candidate"
    result["candidate_status"] = result.candidate_status.fillna("no_candidate")
    sentinel = {"", "off_screen", "off-screen", "no_visible_face", "no-visible-face", "ambiguous", "not_visible"}
    result["reference_visible_face"] = ~result.reference_face_track_id.astype(str).str.strip().str.lower().isin(sentinel)
    result["candidate_available"] = result.predicted_face_track_id.fillna("").astype(str).str.strip().ne("")
    result["top1_match"] = result.reference_visible_face & result.candidate_available & (
        result.predicted_face_track_id.astype(str) == result.reference_face_track_id.astype(str)
    )
    result["abstained"] = result.candidate_status.astype(str).ne("candidate_requires_human_review")
    visible = result.loc[result.reference_visible_face]
    offscreen = result.loc[~result.reference_visible_face]
    summary = {
        "reference_speakers": int(len(result)),
        "visible_face_reference_count": int(len(visible)),
        "visible_face_top1_correct": int(visible.top1_match.sum()) if not visible.empty else 0,
        "visible_face_top1_accuracy": float(visible.top1_match.mean()) if not visible.empty else float("nan"),
        "visible_face_candidate_coverage": float(visible.candidate_available.mean()) if not visible.empty else float("nan"),
        "offscreen_or_ambiguous_reference_count": int(len(offscreen)),
        "offscreen_or_ambiguous_abstention_accuracy": float(offscreen.abstained.mean()) if not offscreen.empty else float("nan"),
        "interpretation": "Agreement with independent reference annotations on this pilot sample only; not identity recognition, a calibrated probability, or evidence of who is speaking outside the annotated clips.",
    }
    return summary, result

def approximate_diarization_error_rate(
    reference: pd.DataFrame,
    hypothesis: pd.DataFrame,
    duration_seconds: float,
    step: float = 0.1,
    collar: float = 0.25,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> dict:
    """Approximate DER on a time grid after optimal anonymous speaker mapping.

    Intended for pilot diagnostics only. Uses a configurable collar and excludes
    overlapping speech samples; it is not a substitute for the full pyannote
    metrics implementation when producing thesis results.
    """
    from scipy.optimize import linear_sum_assignment
    required = {"start_seconds", "end_seconds", "speaker_id"}
    for name, frame in [("reference", reference), ("hypothesis", hypothesis)]:
        if not required.issubset(frame.columns):
            raise ValueError(f"{name} diarisation reference requires columns {sorted(required)}")
    duration_seconds = float(duration_seconds)
    start_seconds = float(start_seconds)
    end_seconds = min(duration_seconds, float(end_seconds)) if end_seconds is not None else duration_seconds
    if step <= 0 or collar < 0 or start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("The diarisation evaluation interval, time step or collar is invalid.")
    ref = reference.to_dict("records")
    hyp = hypothesis.to_dict("records")
    # Clip both reference and hypothesis to the same processed excerpt. Samples
    # outside the excerpt are unobserved, not silence or missed speech.
    ref = [x for x in ref if float(x["start_seconds"]) < end_seconds and float(x["end_seconds"]) > start_seconds]
    hyp = [x for x in hyp if float(x["start_seconds"]) < end_seconds and float(x["end_seconds"]) > start_seconds]
    times = np.arange(start_seconds, end_seconds, float(step))
    boundaries = [max(start_seconds, min(end_seconds, float(x[k]))) for x in ref for k in ("start_seconds", "end_seconds")]
    matrix: dict[tuple[str, str], int] = {}
    ref_speakers = sorted({str(x["speaker_id"]) for x in ref})
    hyp_speakers = sorted({str(x["speaker_id"]) for x in hyp})
    ref_sets, hyp_sets, valid_times = [], [], []
    for t in times:
        if any(abs(t - boundary) <= collar for boundary in boundaries):
            continue
        rs = {str(x["speaker_id"]) for x in ref if float(x["start_seconds"]) <= t < float(x["end_seconds"])}
        hs = {str(x["speaker_id"]) for x in hyp if float(x["start_seconds"]) <= t < float(x["end_seconds"])}
        if len(rs) > 1 or len(hs) > 1:
            continue
        ref_sets.append(rs)
        hyp_sets.append(hs)
        valid_times.append(t)
    for rs, hs in zip(ref_sets, hyp_sets):
        if rs and hs:
            matrix[(next(iter(rs)), next(iter(hs)))] = matrix.get((next(iter(rs)), next(iter(hs))), 0) + 1
    if ref_speakers and hyp_speakers:
        counts = np.zeros((len(ref_speakers), len(hyp_speakers)), dtype=int)
        for i, r in enumerate(ref_speakers):
            for j, h in enumerate(hyp_speakers):
                counts[i, j] = matrix.get((r, h), 0)
        ri, ci = linear_sum_assignment(-counts)
        mapping = {hyp_speakers[j]: ref_speakers[i] for i, j in zip(ri, ci)}
    else:
        mapping = {}
    miss = false_alarm = confusion = ref_time = 0
    for rs, hs in zip(ref_sets, hyp_sets):
        ref_time += len(rs)
        mapped = {mapping.get(x, x) for x in hs}
        if rs and not mapped:
            miss += 1
        elif mapped and not rs:
            false_alarm += 1
        elif rs and mapped:
            if mapped != rs:
                confusion += max(1, len(rs & mapped))
                if len(mapped) > len(rs):
                    false_alarm += len(mapped) - len(rs)
    der = (miss + false_alarm + confusion) / ref_time if ref_time else float("nan")
    return {
        "approximate_DER": der,
        "miss_seconds_approx": miss * step,
        "false_alarm_seconds_approx": false_alarm * step,
        "speaker_confusion_seconds_approx": confusion * step,
        "reference_speech_seconds_approx": ref_time * step,
        "time_step_seconds": step,
        "collar_seconds": collar,
        "evaluation_start_seconds": start_seconds,
        "evaluation_end_seconds": end_seconds,
        "evaluation_duration_seconds": end_seconds - start_seconds,
        "overlap_excluded": True,
        "method_note": "Approximate non-overlap DER clipped to the processed audio interval; use pyannote.metrics with a prespecified protocol for final thesis evaluation.",
    }
