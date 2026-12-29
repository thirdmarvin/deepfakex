"""Unit tests for Modal GPU adapters, checkpoint verification, and no-face safeguard."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from deepfakex.calibration import calibrate_verdict
from deepfakex.forensics import parse_ffprobe_metadata, run_ffprobe
from deepfakex.schemas import ProvenanceSummary

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gpu_worker.adapters as adapters_mod  # noqa: E402
from gpu_worker.adapters import (  # noqa: E402
    AASISTAdapter,
    FTCNAdapter,
    sync_checkpoint,
    verify_checkpoint_file,
)
from gpu_worker.server import app as gpu_worker_app  # noqa: E402


def _make_clip(target: Path, duration: int = 2) -> Path:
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


def test_verify_checkpoint_rejects_empty_and_logs_size(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    empty_file = tmp_path / "empty.pth"
    empty_file.write_bytes(b"")
    with pytest.raises(RuntimeError, match="unexpectedly small"):
        verify_checkpoint_file(empty_file)

    valid_file = tmp_path / "valid.pth"
    valid_file.write_bytes(b"\x00" * 4096)
    with caplog.at_level(logging.INFO, logger="deepfakex.gpu_worker"):
        size = verify_checkpoint_file(valid_file)
    assert size == 4096
    assert "4096 bytes" in caplog.text


def test_sync_checkpoint_copies_from_refs_and_caches(tmp_path: Path) -> None:
    refs_dir = tmp_path / "refs"
    src_weight = refs_dir / "aasist" / "models" / "weights" / "AASIST.pth"
    src_weight.parent.mkdir(parents=True)
    src_weight.write_bytes(b"A" * 8192)

    weights_root = tmp_path / "weights"
    first = sync_checkpoint("aasist", weights_root=weights_root, refs_dir=refs_dir)
    assert first["status"] == "copied_from_refs"
    assert first["size_bytes"] == 8192
    assert Path(first["path"]).is_file()

    second = sync_checkpoint("aasist", weights_root=weights_root, refs_dir=refs_dir)
    assert second["status"] == "cached"
    assert second["size_bytes"] == 8192


def test_ftcn_no_face_safeguard_and_explicit_cuda_label(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clip = _make_clip(tmp_path / "no_face.mp4", duration=2)
    media = parse_ffprobe_metadata(run_ffprobe(clip), include_raw=False)

    adapter = FTCNAdapter(checkpoint_path=None, refs_dir=None)
    adapter.device = "cuda"
    monkeypatch.setattr(adapter, "_load_model", lambda: object())
    monkeypatch.setattr(
        adapters_mod,
        "_extract_rgb_frames",
        lambda *_args, **_kwargs: [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(4)],
    )
    monkeypatch.setattr(adapters_mod, "_crop_faces_from_frames", lambda *_args, **_kwargs: [])

    signal, frames = adapter.infer(clip, media)
    assert frames is None
    assert signal.name == "video_face"
    assert signal.status == "not_applicable"
    assert signal.backend == "modal_gpu:cuda:ftcn_tt"
    assert signal.fake_probability is None
    assert signal.confidence == 0.0
    assert signal.metrics["faces_detected"] == 0

    # Verify calibration handles not_applicable video_face cleanly
    verdict = calibrate_verdict(ProvenanceSummary(status="missing"), [signal])
    assert verdict.label == "inconclusive"
    assert verdict.band == "inconclusive"


def test_explicit_backend_labels_cuda_vs_local_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ftcn = FTCNAdapter(checkpoint_path=None, refs_dir=None)
    ftcn.device = "cuda"
    assert ftcn.backend_label == "modal_gpu:cuda:ftcn_tt"

    aasist = AASISTAdapter(checkpoint_path=None, refs_dir=None)
    aasist.device = "cuda"
    assert aasist.backend_label == "modal_gpu:cuda:aasist"

    # Without mounted checkpoints/torch, /infer must explicitly label CPU fallback
    monkeypatch.delenv("DEEPFAKEX_GPU_BACKEND_TOKEN", raising=False)
    monkeypatch.delenv("FTCN_CHECKPOINT", raising=False)
    monkeypatch.delenv("AASIST_CHECKPOINT", raising=False)

    clip = _make_clip(tmp_path / "cpu_fallback.mp4", duration=2)
    client = TestClient(gpu_worker_app)
    with clip.open("rb") as handle:
        resp = client.post("/infer", files={"file": ("cpu_fallback.mp4", handle, "video/mp4")})
    assert resp.status_code == 200
    signals = {s["name"]: s for s in resp.json()["signals"]}
    assert signals["video_face"]["backend"] == "cpu_forensic_baseline"
    assert signals["audio_spectrogram"]["backend"] == "cpu_forensic_baseline"


def test_remote_gpu_timeout_env_and_error_logging_before_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import httpx
    from deepfakex.detectors import get_gpu_timeout_sec, query_remote_gpu_backend

    monkeypatch.setenv("DEEPFAKEX_GPU_TIMEOUT_SEC", "195")
    assert get_gpu_timeout_sec() == 195.0

    captured_timeout: dict[str, httpx.Timeout] = {}

    def _fake_post(*args, **kwargs):
        captured_timeout["val"] = kwargs["timeout"]
        raise httpx.ReadTimeout("timed out waiting for GPU_L4")

    monkeypatch.setattr(httpx, "post", _fake_post)
    sample = tmp_path / "dummy.mp4"
    sample.write_bytes(b"fakebytes")

    with caplog.at_level(logging.WARNING, logger="deepfakex.detectors"):
        res = query_remote_gpu_backend(sample, "https://example.modal.run")
    assert res is None
    assert captured_timeout["val"].connect == 30.0
    assert captured_timeout["val"].read == 195.0
    assert "ReadTimeout" in caplog.text
    assert "falling back to cpu_forensic_baseline" in caplog.text


def test_require_gpu_raises_instead_of_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx
    from deepfakex.app import app as main_app
    from deepfakex.detectors import GPUBackendError, run_detectors

    clip = _make_clip(tmp_path / "require_gpu.mp4", duration=2)
    media = parse_ffprobe_metadata(run_ffprobe(clip), include_raw=False)

    monkeypatch.setenv("DEEPFAKEX_REQUIRE_GPU", "1")
    monkeypatch.setenv("DEEPFAKEX_GPU_BACKEND_URL", "https://example.modal.run")

    def _fake_503(*args, **kwargs):
        req = httpx.Request("POST", "https://example.modal.run/infer")
        resp = httpx.Response(503, text="GPU queue overloaded", request=req)
        raise httpx.HTTPStatusError("503", request=req, response=resp)

    monkeypatch.setattr(httpx, "post", _fake_503)

    with pytest.raises(GPUBackendError, match="HTTP 503.*GPU queue overloaded"):
        run_detectors(clip, media)

    # Also verify /analyze returns HTTP 503 cleanly when DEEPFAKEX_REQUIRE_GPU=1
    client = TestClient(main_app)
    with clip.open("rb") as handle:
        resp = client.post("/analyze", files={"file": ("require_gpu.mp4", handle, "video/mp4")})
    assert resp.status_code == 503
    assert "GPU queue overloaded" in resp.json()["detail"]

