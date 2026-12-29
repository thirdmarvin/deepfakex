"""End-to-end tests for the FastAPI /health and /analyze endpoints."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepfakex.app import app


def _make_sample_mp4(target: Path, width: int = 1920, height: int = 1080, duration: int = 2) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size={width}x{height}:rate=30",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-metadata",
        "comment=deepfakex_test_marker",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def test_health_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DEEPFAKEX_OUTPUTS_DIR", str(tmp_path / "outputs"))
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ffprobe_available"] is True
    assert body["c2pa_available"] is True
    assert body["phase"] == 2


def test_analyze_valid_mp4_and_save_dossier(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    outputs_dir = tmp_path / "outputs"
    monkeypatch.setenv("DEEPFAKEX_OUTPUTS_DIR", str(outputs_dir))

    sample = _make_sample_mp4(tmp_path / "sample_1080p.mp4", width=1920, height=1080, duration=2)
    expected_sha256 = hashlib.sha256(sample.read_bytes()).hexdigest()

    client = TestClient(app)
    with sample.open("rb") as handle:
        resp = client.post(
            "/analyze",
            files={"file": ("sample_1080p.mp4", handle, "video/mp4")},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["sha256"] == expected_sha256
    assert data["size_bytes"] == sample.stat().st_size
    assert data["filename"] == "sample_1080p.mp4"
    assert data["verdict"]["band"] == "inconclusive"
    assert data["verdict"]["label"] == "inconclusive"
    assert data["provenance"]["c2pa_present"] is False
    assert data["provenance"]["c2pa_sdk_available"] is True

    signal_names = {s["name"] for s in data["signals"]}
    assert signal_names == {"compression_quality", "video_face", "audio_spectrogram", "lip_sync"}

    assert len(data["media"]["video_streams"]) == 1
    vstream = data["media"]["video_streams"][0]
    assert vstream["codec_name"] == "h264"
    assert vstream["width"] == 1920
    assert vstream["height"] == 1080
    assert vstream["fps"] == pytest.approx(30.0, abs=0.5)

    assert len(data["media"]["audio_streams"]) == 1
    assert data["media"]["audio_streams"][0]["codec_name"] == "aac"
    assert data["media"]["tags"].get("comment") == "deepfakex_test_marker"

    saved_path = Path(data["saved_to"])
    assert saved_path.is_file()
    saved_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved_json["sha256"] == expected_sha256


def test_analyze_rejects_empty_and_invalid_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DEEPFAKEX_OUTPUTS_DIR", str(tmp_path / "outputs"))
    client = TestClient(app)

    empty_resp = client.post(
        "/analyze",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert empty_resp.status_code == 400

    bad_resp = client.post(
        "/analyze",
        files={"file": ("not_media.mp4", b"this is not a video", "video/mp4")},
    )
    assert bad_resp.status_code == 422
