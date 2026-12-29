"""Tests for Phase 3 live chunk triage (/analyze-chunk, /ws/triage) and GPU worker."""

from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepfakex.app import app

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gpu_worker.server import app as gpu_worker_app  # noqa: E402


def _make_chunk_mp4(target: Path, duration: int = 4) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=640x360:rate=24",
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
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def test_analyze_chunk_http_and_authorization_guard(tmp_path: Path) -> None:
    chunk = _make_chunk_mp4(tmp_path / "chunk_4s.mp4", duration=4)
    client = TestClient(app)

    # Unauthorized streams must be rejected
    with chunk.open("rb") as handle:
        denied = client.post(
            "/analyze-chunk?authorized_stream=false",
            files={"file": ("chunk_4s.mp4", handle, "video/mp4")},
        )
    assert denied.status_code == 403

    # Authorized 4s chunk succeeds and returns a triage badge (separate from full dossier)
    with chunk.open("rb") as handle:
        resp = client.post(
            "/analyze-chunk?stream_id=meet-01&chunk_index=2&source_type=meeting&authorized_stream=true",
            files={"file": ("chunk_4s.mp4", handle, "video/mp4")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "live_chunk"
    assert body["stream_id"] == "meet-01"
    assert body["chunk_index"] == 2
    assert body["source_type"] == "meeting"
    assert body["within_target_window"] is True
    assert body["badge"] in {
        "green_clear",
        "amber_review",
        "red_alert",
        "inconclusive_compressed",
    }
    assert "Triage badge only" in body["summary"]


def test_ws_triage_authorized_and_unauthorized(tmp_path: Path) -> None:
    chunk = _make_chunk_mp4(tmp_path / "ws_chunk.mp4", duration=4)
    encoded = base64.b64encode(chunk.read_bytes()).decode("ascii")
    client = TestClient(app)

    with client.websocket_connect("/ws/triage") as ws:
        ws.send_json({"authorized_stream": False, "data_b64": encoded})
        err_msg = ws.receive_json()
        assert "error" in err_msg

        ws.send_json(
            {
                "stream_id": "webrtc-demo",
                "chunk_index": 0,
                "source_type": "webrtc",
                "authorized_stream": True,
                "filename": "ws_chunk.mp4",
                "data_b64": encoded,
            }
        )
        ok_msg = ws.receive_json()
        assert ok_msg["mode"] == "live_chunk"
        assert ok_msg["stream_id"] == "webrtc-demo"
        assert ok_msg["within_target_window"] is True
        assert "badge" in ok_msg


def test_gpu_worker_health_and_infer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DEEPFAKEX_GPU_BACKEND_TOKEN", "secret-token")
    chunk = _make_chunk_mp4(tmp_path / "gpu_test.mp4", duration=2)
    client = TestClient(gpu_worker_app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["service"] == "deepfakex-gpu-worker"

    with chunk.open("rb") as handle:
        unauth = client.post("/infer", files={"file": ("gpu_test.mp4", handle, "video/mp4")})
    assert unauth.status_code == 401

    with chunk.open("rb") as handle:
        ok = client.post(
            "/infer",
            headers={"Authorization": "Bearer secret-token"},
            files={"file": ("gpu_test.mp4", handle, "video/mp4")},
        )
    assert ok.status_code == 200
    data = ok.json()
    assert len(data["signals"]) == 3
    names = {s["name"] for s in data["signals"]}
    assert names == {"video_face", "audio_spectrogram", "lip_sync"}
