import numpy as np
import pandas as pd

import src.video_features as video_features
from src.schema import load_config


class FakeCapture:
    def __init__(self, _path):
        self.position_ms = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == video_features.cv2.CAP_PROP_FPS:
            return 10.0
        if prop == video_features.cv2.CAP_PROP_FRAME_COUNT:
            return 100.0
        return 0.0

    def set(self, _prop, value):
        self.position_ms = value
        return True

    def read(self):
        return True, np.zeros((8, 8, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, rows_factory):
        self.rows_factory = rows_factory

    def detect(self, inputs, **_kwargs):
        return pd.DataFrame(self.rows_factory(inputs))


def _face_row(path, cfg, *, face_score=0.99, x=10, y=10, width=40, height=40, au_value=0.2):
    row = {
        "input": path,
        "FaceRectX": x,
        "FaceRectY": y,
        "FaceRectWidth": width,
        "FaceRectHeight": height,
        "FaceScore": face_score,
    }
    row.update({feature: au_value for feature in cfg["au_features"]})
    return row


def test_no_face_placeholder_is_not_counted_as_valid_frame(monkeypatch, tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(video_features.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(video_features.cv2, "imwrite", lambda _path, _frame: True)
    cfg = load_config()

    def rows(inputs):
        return [
            _face_row(path, cfg, face_score=0.0, x=np.nan, y=np.nan, width=np.nan, height=np.nan)
            for path in inputs
        ]

    result = video_features.extract_statement_aus(
        video, 0.0, 0.1, sample_interval=0.1, detector=FakeDetector(rows)
    )
    assert result["valid_frame_count"] == 0
    assert result["no_face_frame_count"] == 2
    assert result["valid_frame_fraction"] == 0.0
    assert np.isnan(result["AU01"])


def test_real_face_with_complete_aus_counts_as_valid(monkeypatch, tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(video_features.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(video_features.cv2, "imwrite", lambda _path, _frame: True)
    cfg = load_config()

    def rows(inputs):
        return [_face_row(path, cfg) for path in inputs]

    result = video_features.extract_statement_aus(
        video, 0.0, 0.1, sample_interval=0.1, detector=FakeDetector(rows)
    )
    assert result["valid_frame_count"] == 2
    assert result["no_face_frame_count"] == 0
    assert result["valid_frame_fraction"] == 1.0
    assert result["AU01"] == 0.2



def test_missing_au45_is_preserved_as_missing_for_manual_facs_coding(monkeypatch, tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(video_features.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(video_features.cv2, "imwrite", lambda _path, _frame: True)
    cfg = load_config()

    def rows(inputs):
        result = []
        for path in inputs:
            row = _face_row(path, cfg)
            row.pop("AU45")  # Detectorv2 does not expose blink AU45 in the standard 20-AU set.
            result.append(row)
        return result

    result = video_features.extract_statement_aus(
        video, 0.0, 0.1, sample_interval=0.1, detector=FakeDetector(rows)
    )
    assert result["valid_frame_count"] == 2
    assert result["unsupported_au_columns"] == ["AU45"]
    assert np.isnan(result["AU45"])
    assert result["frame_observations"][0]["AU45_coding_source"].startswith("PENDING_MANUAL")
