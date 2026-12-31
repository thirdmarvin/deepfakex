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
    monkeypatch.setattr(
        adapters_mod,
        "_extract_aligned_ftcn_clips",
        lambda *_args, **_kwargs: ([], 0, "none"),
    )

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


def test_portrait_video_preserves_aspect_ratio_without_stretching(tmp_path: Path) -> None:
    """9:16 portrait clips (e.g. WhatsApp mobile video) must be pillarboxed into 640x640, not stretched."""
    import shutil

    portrait_clip = tmp_path / "portrait_9x16.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=360x640:d=1:r=8",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(portrait_clip),
        ],
        check=True,
    )
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None

    frames = adapters_mod._extract_rgb_frames(portrait_clip, ffmpeg_bin, fps=4.0, max_frames=4)
    assert len(frames) >= 1
    frame = frames[0]
    assert frame.shape == (640, 640, 3)
    # Left/right pillarbox borders must be black (<20), while center 360px column is white (>200)
    assert float(frame[:, :80, :].mean()) < 20.0
    assert float(frame[:, -80:, :].mean()) < 20.0
    assert float(frame[:, 220:420, :].mean()) > 200.0


def test_dual_gpu_ftcn_and_aasist_both_ok_in_same_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify /infer can return both modal_gpu:cuda:ftcn_tt (ok) and modal_gpu:cuda:aasist (ok) together."""
    from deepfakex.schemas import DetectorSignal
    import gpu_worker.server as worker_server

    clip = _make_clip(tmp_path / "face_visible.mp4", duration=2)

    class _FakeFTCN:
        backend_label = "modal_gpu:cuda:ftcn_tt"

        def is_ready(self) -> bool:
            return True

        def infer(self, file_path: Path, media):
            gray = np.zeros((8, 120, 160), dtype=np.float32)
            return (
                DetectorSignal(
                    name="video_face",
                    status="ok",
                    backend=self.backend_label,
                    fake_probability=0.88,
                    confidence=0.85,
                    metrics={"sampled_frames": 16, "faces_detected": 16, "clip_frames": 32},
                    notes="FTCN+TT PyTorch temporal face-forgery inference completed.",
                ),
                gray,
            )

    class _FakeAASIST:
        backend_label = "modal_gpu:cuda:aasist"

        def is_ready(self) -> bool:
            return True

        def infer(self, file_path: Path, media):
            pcm = np.zeros((32000,), dtype=np.float32)
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="ok",
                    backend=self.backend_label,
                    fake_probability=0.85,
                    confidence=0.80,
                    metrics={"windows_evaluated": 1},
                    notes="AASIST PyTorch audio anti-spoofing inference completed.",
                ),
                pcm,
            )

    monkeypatch.delenv("DEEPFAKEX_GPU_BACKEND_TOKEN", raising=False)
    monkeypatch.setattr(worker_server, "_get_adapters", lambda: (_FakeFTCN(), _FakeAASIST()))

    client = TestClient(gpu_worker_app)
    with clip.open("rb") as handle:
        resp = client.post("/infer", files={"file": ("face_visible.mp4", handle, "video/mp4")})

    assert resp.status_code == 200
    signals = [DetectorSignal.model_validate(s) for s in resp.json()["signals"]]
    by_name = {s.name: s for s in signals}

    assert by_name["video_face"].status == "ok"
    assert by_name["video_face"].backend == "modal_gpu:cuda:ftcn_tt"
    assert by_name["audio_spectrogram"].status == "ok"
    assert by_name["audio_spectrogram"].backend == "modal_gpu:cuda:aasist"

    verdict = calibrate_verdict(ProvenanceSummary(status="missing"), signals)
    assert verdict.label == "likely_fake"
    assert verdict.band in {"fake_moderate", "fake_high"}
    assert verdict.calibration.fused_fake_probability is not None
    assert verdict.calibration.fused_fake_probability > 0.80
    assert "video_face" in verdict.calibration.weights_used
    assert "audio_spectrogram" in verdict.calibration.weights_used


def test_preprocess_aasist_audio_normalizes_clipping_and_filters_silence() -> None:
    """Verify AASIST audio preprocessing removes DC offset, prevents clipping, pads/slices to 64600, and drops silent windows."""
    # Build 2 windows: first window pure silence, second window loud clipped sine with DC offset
    t = np.linspace(0, 4.04, 64600, endpoint=False, dtype=np.float32)
    silent_seg = np.zeros(64600, dtype=np.float32)
    loud_seg = (1.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15).astype(np.float32)
    pcm = np.concatenate([silent_seg, loud_seg])

    windows, stats = adapters_mod.preprocess_aasist_audio(pcm, nb_samp=64600)
    assert len(windows) >= 1
    assert all(w.shape == (64600,) for w in windows)
    assert all(float(np.max(np.abs(w))) <= 1.0 for w in windows)
    assert stats["clipped_samples_before_norm"] > 0
    assert stats["active_windows"] < stats["total_windows"]

    # Short clip (< 64600 samples) must be tiled cleanly to exact 64600 length
    short_pcm = (0.1 * np.sin(2.0 * np.pi * 300.0 * t[:16000])).astype(np.float32)
    short_windows, _ = adapters_mod.preprocess_aasist_audio(short_pcm, nb_samp=64600)
    assert len(short_windows) == 1
    assert short_windows[0].shape == (64600,)
    assert float(np.max(np.abs(short_windows[0]))) <= 1.0


def test_ftcn_state_dict_loads_into_model_network_and_rejects_mismatch() -> None:
    """Regression test: FTCN checkpoint keys (`resnet.*`) must load into `model.network`, not outer wrapper."""

    class _InnerNetwork:
        def __init__(self) -> None:
            self._state = {
                "resnet.s1.weight": np.zeros((3, 3), dtype=np.float32),
                "resnet.head.weight": np.zeros((1, 4), dtype=np.float32),
                "resnet.head.bias": np.zeros((1,), dtype=np.float32),
            }
            self.loaded_strict: bool | None = None

        def state_dict(self) -> dict[str, np.ndarray]:
            return dict(self._state)

        def load_state_dict(self, state: dict[str, np.ndarray], strict: bool = True) -> None:
            self.loaded_strict = strict
            for k, v in state.items():
                if k in self._state:
                    self._state[k] = v

    class _OuterModelBaseWrapper:
        def __init__(self) -> None:
            self.network = _InnerNetwork()

        def state_dict(self) -> dict[str, np.ndarray]:
            return {f"network.{k}": v for k, v in self.network.state_dict().items()}

    # 1. Raw `resnet.*` checkpoint (matches ModelBase.save_models output) loads 3/3 into model.network
    wrapper = _OuterModelBaseWrapper()
    ckpt = {
        "module.resnet.s1.weight": np.ones((3, 3), dtype=np.float32) * 2.0,
        "module.resnet.head.weight": np.ones((1, 4), dtype=np.float32) * 3.0,
        "module.resnet.head.bias": np.ones((1,), dtype=np.float32) * 4.0,
    }
    loaded, total = adapters_mod.load_ftcn_state_dict_into_model(wrapper, ckpt, min_match_ratio=0.90)
    assert (loaded, total) == (3, 3)
    assert wrapper.network.loaded_strict is True
    assert float(wrapper.network.state_dict()["resnet.head.bias"][0]) == 4.0

    # 2. `network.resnet.*` prefixed checkpoint also loads cleanly into model.network
    wrapper2 = _OuterModelBaseWrapper()
    prefixed_ckpt = {
        "network.resnet.s1.weight": np.ones((3, 3), dtype=np.float32) * 5.0,
        "network.resnet.head.weight": np.ones((1, 4), dtype=np.float32) * 6.0,
        "network.resnet.head.bias": np.ones((1,), dtype=np.float32) * 7.0,
    }
    loaded2, total2 = adapters_mod.load_ftcn_state_dict_into_model(wrapper2, prefixed_ckpt, min_match_ratio=0.90)
    assert (loaded2, total2) == (3, 3)
    assert float(wrapper2.network.state_dict()["resnet.head.bias"][0]) == 7.0

    # 3. Mismatched checkpoint (<90% matched keys) MUST raise RuntimeError instead of silently running random weights
    wrapper3 = _OuterModelBaseWrapper()
    bad_ckpt = {"wrong.prefix.weight": np.ones((3, 3), dtype=np.float32)}
    with pytest.raises(RuntimeError, match="FTCN checkpoint key mismatch"):
        adapters_mod.load_ftcn_state_dict_into_model(wrapper3, bad_ckpt, min_match_ratio=0.90)


def test_native_fps_extraction_preserves_consecutive_frames(tmp_path: Path) -> None:
    """Verify fps=None decodes native consecutive frames (not 8 fps subsampled)."""
    import shutil

    clip = tmp_path / "native_30fps.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=30:duration=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        capture_output=True,
    )
    frames = adapters_mod._extract_rgb_frames(clip, ffmpeg_bin, fps=None, max_frames=40, canvas_size=128)
    assert len(frames) >= 32
    assert frames[0].shape == (128, 128, 3)


def test_estimate_nonreflective_similarity_2x3_and_clip_locked_windows() -> None:
    """Verify exact 4-DOF similarity recovery and multi-clip contiguous windowing."""
    tgt = adapters_mod.FTCN_STD_POINTS_256 * (224.0 / 256.0)
    # Apply known rotation (15 deg), scale (0.8), and translation (+40, +25) to construct synthetic src_pts
    theta = np.deg2rad(15.0)
    scale = 1.25
    c, s = scale * np.cos(theta), scale * np.sin(theta)
    tx, ty = 40.0, 25.0
    true_m = np.array([[c, s, tx], [-s, c, ty]], dtype=np.float64)
    src_h = np.hstack([tgt.astype(np.float64), np.ones((5, 1), dtype=np.float64)])
    warped = (src_h @ true_m.T).astype(np.float32)

    # Recover transform from `tgt` -> `warped`
    est = adapters_mod.estimate_nonreflective_similarity_2x3(tgt, warped)
    assert np.allclose(est, true_m, atol=1e-3)

    # Multi-clip windowing: 96 consecutive frames -> 3 evenly spaced 32-frame clips
    windows_96 = adapters_mod._select_contiguous_clip_indices(list(range(96)), clip_len=32, max_clips=3)
    assert len(windows_96) == 3
    assert all(len(w) == 32 for w in windows_96)
    assert windows_96[0][0] == 0
    assert windows_96[-1][-1] == 95
    # Verify consecutive frame steps inside each clip (step == 1)
    assert all(w[i + 1] - w[i] == 1 for w in windows_96 for i in range(31))

    # Short track (<32 frames) -> smooth reflective padding to exact 32 frames
    windows_short = adapters_mod._select_contiguous_clip_indices(list(range(10)), clip_len=32, max_clips=3)
    assert len(windows_short) == 1
    assert len(windows_short[0]) == 32
    assert all(abs(windows_short[0][i + 1] - windows_short[0][i]) <= 1 for i in range(31))


def test_worker_url_env_var_swap_and_modal_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEEPFAKEX_WORKER_URL configures the GPU worker with a single env var and takes precedence over legacy alias."""
    from deepfakex.detectors import get_gpu_backend_url, is_gpu_backend_configured

    monkeypatch.delenv("DEEPFAKEX_WORKER_URL", raising=False)
    monkeypatch.delenv("DEEPFAKEX_GPU_BACKEND_URL", raising=False)
    assert get_gpu_backend_url() == ""
    assert is_gpu_backend_configured() is False

    # Legacy alias still works
    monkeypatch.setenv(
        "DEEPFAKEX_GPU_BACKEND_URL",
        "https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run",
    )
    assert get_gpu_backend_url() == "https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run"
    assert is_gpu_backend_configured() is True

    # DEEPFAKEX_WORKER_URL overrides for single-env-var Cloud Run swap
    monkeypatch.setenv("DEEPFAKEX_WORKER_URL", "https://deepfakex-gpu-worker-example.a.run.app")
    assert get_gpu_backend_url() == "https://deepfakex-gpu-worker-example.a.run.app"
    assert is_gpu_backend_configured() is True




