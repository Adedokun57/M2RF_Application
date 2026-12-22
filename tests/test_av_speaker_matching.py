import pandas as pd

from src.av_speaker_matching import estimate_face_speaker_candidates


def test_face_speaker_candidates_rank_synchronised_mouth_activity_for_review():
    times = [i * 0.25 for i in range(12)]
    frame_index = pd.DataFrame({"sample_index": range(len(times)), "timestamp_seconds": times})
    # A single face has higher AU25+AU26 during the two speech intervals.
    signal = [0.1, 0.1, 2.0, 2.2, 0.1, 0.1, 0.1, 2.1, 2.0, 0.1, 0.1, 0.1]
    samples = pd.DataFrame({
        "timestamp_seconds": times,
        "sample_index": range(len(times)),
        "face_track_id": ["FACE_001"] * len(times),
        "mouth_activity_raw": signal,
        "mouth_motion_raw": signal,
    })
    diar = pd.DataFrame([
        {"start_seconds": 0.5, "end_seconds": 1.0, "speaker_id": "SPK_A"},
        {"start_seconds": 1.75, "end_seconds": 2.25, "speaker_id": "SPK_A"},
    ])
    got = estimate_face_speaker_candidates(samples, frame_index, diar, min_speech_samples=3, min_non_speech_samples=3, min_turns=2)
    assert len(got) == 1
    assert got.iloc[0].candidate_status == "candidate_requires_human_review"
    assert got.iloc[0].review_status == "pending"
    assert got.iloc[0].association_score > 0


def test_face_speaker_matching_excludes_frames_outside_diarisation_coverage():
    import pytest
    from src.av_speaker_matching import AVMatchingError
    times = [0.0, 0.25, 0.5, 0.75, 1.0, 10.0, 10.25, 10.5, 10.75, 11.0]
    frame_index = pd.DataFrame({"sample_index": range(len(times)), "timestamp_seconds": times})
    motion = [100, 100, 100, 100, 100, 0.1, 2, 0.2, 2, 0.1]
    samples = pd.DataFrame({
        "sample_index": range(len(times)), "timestamp_seconds": times,
        "face_track_id": ["FACE_001"] * len(times),
        "mouth_motion_raw": motion,
    })
    diar = pd.DataFrame([
        {"start_seconds": 10.1, "end_seconds": 10.4, "speaker_id": "SPK_A"},
        {"start_seconds": 10.6, "end_seconds": 10.9, "speaker_id": "SPK_A"},
    ])
    from src.av_speaker_matching import estimate_face_speaker_candidates
    got = estimate_face_speaker_candidates(
        samples, frame_index, diar,
        min_speech_samples=1, min_non_speech_samples=1, min_turns=1,
        analysis_interval=(10.0, 11.0),
    )
    assert got.empty or set(got.speaker_id) == {"SPK_A"}
    with pytest.raises(AVMatchingError, match="does not overlap"):
        estimate_face_speaker_candidates(
            samples, frame_index, diar,
            analysis_interval=(2.0, 3.0),
        )


def test_face_speaker_reference_reports_accuracy_and_offscreen_abstention():
    from src.pilot_validation import evaluate_face_speaker_reference
    reference = pd.DataFrame([
        {"speaker_id": "SPK_A", "reference_face_track_id": "FACE_001"},
        {"speaker_id": "SPK_B", "reference_face_track_id": "OFF_SCREEN"},
    ])
    candidates = pd.DataFrame([
        {"speaker_id": "SPK_A", "face_track_id": "FACE_001", "association_score": 0.8, "candidate_status": "candidate_requires_human_review"},
        {"speaker_id": "SPK_B", "face_track_id": "FACE_002", "association_score": -0.1, "candidate_status": "insufficient_or_no_positive_synchrony"},
    ])
    summary, compared = evaluate_face_speaker_reference(reference, candidates)
    assert summary["visible_face_top1_accuracy"] == 1.0
    assert summary["offscreen_or_ambiguous_abstention_accuracy"] == 1.0
    assert compared.top1_match.tolist() == [True, False]


def test_au_reference_comparison_checks_keys_and_reports_correlation_and_error():
    import pytest
    from src.pilot_validation import compare_au_reference

    ref = pd.DataFrame([
        {"statement_id": f"S{i}", "speaker_id": "SPK_A", "AU01": float(i), "AU25": float(i * 2)}
        for i in range(1, 6)
    ])
    auto = pd.DataFrame([
        {"statement_id": f"S{i}", "speaker_id": "SPK_A", "AU01": float(i) + 0.1, "AU25": float(i * 2) + 0.2}
        for i in range(1, 6)
    ])
    summary, metrics = compare_au_reference(ref, auto, ["AU01", "AU25"], comparable_scale=True)
    assert summary["matched_statements"] == 5
    assert metrics.spearman_correlation.min() > 0.999
    assert metrics.mean_absolute_error.notna().all()

    auto.loc[0, "speaker_id"] = "SPK_B"
    with pytest.raises(ValueError, match="Speaker IDs disagree"):
        compare_au_reference(ref, auto, ["AU01", "AU25"])
