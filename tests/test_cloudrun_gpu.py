"""Tests for Cloud Run NVIDIA L4 GPU server, Dockerfile, deploy script, and Modal parity check."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepfakex.schemas import ContainerMetadata, DetectorSignal, ProvenanceSummary, StreamSummary
from gpu_worker import cloudrun_server


def _load_parity_module():
    script_path = REPO_ROOT / "scripts" / "parity_check.py"
    spec = importlib.util.spec_from_file_location("parity_check", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cloudrun_healthz_gates_on_startup_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /healthz must return 503 until all startup weights are loaded, then 200."""
    monkeypatch.setenv("DEEPFAKEX_SKIP_STARTUP_WARMUP", "1")
    cloudrun_server._STARTUP_STATE["ready"] = False
    cloudrun_server._STARTUP_STATE["loading"] = True
    cloudrun_server._STARTUP_STATE["loaded_models"] = {
        "yunet": True,
        "ftcn_tt": False,
        "wav2vec2": False,
        "xlsr_sls": False,
    }
    cloudrun_server._STARTUP_STATE["errors"] = {}

    with TestClient(cloudrun_server.app) as client:
        resp_unready = client.get("/healthz")
        assert resp_unready.status_code == 503
        body_unready = resp_unready.json()
        assert body_unready["ready"] is False
        assert body_unready["status"] == "loading"

        # Mark all 4 required weights loaded
        cloudrun_server._STARTUP_STATE["ready"] = True
        cloudrun_server._STARTUP_STATE["loading"] = False
        cloudrun_server._STARTUP_STATE["loaded_models"] = {
            "yunet": True,
            "ftcn_tt": True,
            "wav2vec2": True,
            "xlsr_sls": True,
        }

        resp_ready = client.get("/healthz")
        assert resp_ready.status_code == 200
        body_ready = resp_ready.json()
        assert body_ready["ready"] is True
        assert body_ready["status"] == "ok"
        assert all(body_ready["loaded_models"].values())


def test_cloudrun_infer_returns_forensic_report_v1_compatible_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /infer returns raw ML, C2PA provenance, modality_conflict, escalation_reason,
    locked 0.55 operating_cutoff, and shadow_signals compatible with deepfakex_forensic_report.v1.
    """
    monkeypatch.setenv("DEEPFAKEX_SKIP_STARTUP_WARMUP", "1")
    monkeypatch.setenv("DEEPFAKEX_ENABLE_MATH_TELEMETRY", "1")

    class _FakeFTCN:
        def infer(self, _path: Path, _media: ContainerMetadata):
            sig = DetectorSignal(
                name="video_face",
                status="ok",
                backend="modal_gpu:cuda:ftcn_tt",
                fake_probability=0.0001,
                confidence=0.85,
                metrics={
                    "sampled_frames": 128,
                    "faces_detected": 128,
                    "clip_probs": [0.0001, 0.0001, 0.0001],
                    "alignment_mode": "yunet_clip_locked_5pt",
                    "overlay_source": "SERVER_VERIFIED",
                    "checkpoint": "ftcn_tt.pth",
                    "weights_loaded_keys": 412,
                    "weights_total_keys": 412,
                },
            )
            return sig, []

    class _FakeVoice:
        def infer(self, _path: Path, _media: ContainerMetadata):
            sig = DetectorSignal(
                name="audio_spectrogram",
                status="ok",
                backend="modal_gpu:cuda:wav2vec2_xlsr_ensemble",
                fake_probability=0.6836,
                confidence=0.85,
                metrics={
                    "wav2vec2_score": 0.9114,
                    "xlsr_sls_score": 0.0001,
                    "primary_weight": 0.75,
                },
            )
            return sig, np.zeros(1600, dtype=np.float32)

    fake_media = ContainerMetadata(
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        duration_sec=6.6,
        size_bytes=1024,
        bit_rate=3800000,
        nb_streams=2,
        video_streams=[
            StreamSummary(index=0, codec_type="video", codec_name="h264", width=720, height=1280, fps=25.0, bit_rate=3500000)
        ],
        audio_streams=[
            StreamSummary(index=1, codec_type="audio", codec_name="aac", sample_rate=48000, channels=2, bit_rate=192000)
        ],
    )
    fake_prov = ProvenanceSummary(
        status="signed_untrusted",
        c2pa_present=True,
        c2pa_sdk_available=True,
        claim_generator="HeyGen",
        signer="HeyGen Technology Inc.",
        c2pa_ai_generator="heygen",
        metadata_flags=["c2pa_ai_generator_detected"],
    )

    monkeypatch.setattr(cloudrun_server, "run_ffprobe", lambda _p: {})
    monkeypatch.setattr(cloudrun_server, "parse_ffprobe_metadata", lambda _r, include_raw=False: fake_media)
    monkeypatch.setattr(cloudrun_server, "inspect_provenance", lambda _p, _m: fake_prov)
    monkeypatch.setattr(cloudrun_server, "_get_loaded_adapters", lambda: (_FakeFTCN(), _FakeVoice()))

    cloudrun_server._STARTUP_STATE["ready"] = True
    cloudrun_server._STARTUP_STATE["loading"] = False

    with TestClient(cloudrun_server.app) as client:
        resp = client.post(
            "/infer",
            files={"file": ("fake.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        )
        assert resp.status_code == 200
        data: dict[str, Any] = resp.json()
        assert data["schema_version"] == "deepfakex_forensic_report.v1"
        assert data["operating_cutoff"] == 0.55
        assert data["modality_conflict"] is True
        assert data["escalation_reason"] == "modality_conflict_with_c2pa_ai_provenance"
        assert data["c2pa_ai_generator"] == "heygen"
        assert data["verdict"]["label"] == "likely_fake"
        assert data["verdict"]["band"] == "fake_moderate"
        assert data["verdict"]["fused_fake_probability"] < 0.35
        assert data["provenance"]["claim_generator"] == "HeyGen"
        assert [s["name"] for s in data["signals"]] == [
            "video_face",
            "audio_spectrogram",
            "lip_sync",
        ]
        assert "math_forensics" in data["shadow_signals"]


def test_parity_check_extract_and_compare() -> None:
    parity = _load_parity_module()

    modal_payload = {
        "verdict": {
            "label": "likely_fake",
            "band": "fake_moderate",
            "calibration": {
                "fused_fake_probability": 0.2861,
                "escalation_reason": "modality_conflict_strict_no_c2pa_fake",
            },
        },
        "provenance": {
            "c2pa_present": False,
            "status": "missing",
            "claim_generator": None,
            "signer": None,
            "c2pa_ai_generator": None,
        },
        "signals": [
            {"name": "video_face", "fake_probability": 0.0001, "metrics": {}},
            {
                "name": "audio_spectrogram",
                "fake_probability": 0.6836,
                "metrics": {"wav2vec2_score": 0.9114, "xlsr_sls_score": 0.0001},
            },
        ],
    }

    cloudrun_payload = {
        "escalation_reason": "modality_conflict_strict_no_c2pa_fake",
        "verdict": {
            "label": "likely_fake",
            "band": "fake_moderate",
            "fused_fake_probability": 0.2865,
        },
        "provenance": {
            "c2pa_present": False,
            "status": "missing",
            "claim_generator": None,
            "signer": None,
            "c2pa_ai_generator": None,
        },
        "signals": [
            {"name": "video_face", "fake_probability": 0.0002, "metrics": {}},
            {
                "name": "audio_spectrogram",
                "fake_probability": 0.6840,
                "metrics": {"wav2vec2_score": 0.9118, "xlsr_sls_score": 0.0001},
            },
        ],
    }

    mf = parity.extract_parity_fields(modal_payload)
    cf = parity.extract_parity_fields(cloudrun_payload)
    cmp_ok = parity.compare_parity(mf, cf, tol=0.01)
    assert cmp_ok["passed"] is True

    # Introduce an escalation mismatch -> must fail parity
    cf_bad = dict(cf)
    cf_bad["escalation_reason"] = "modality_conflict_suspicious_audio"
    cmp_fail = parity.compare_parity(mf, cf_bad, tol=0.01)
    assert cmp_fail["passed"] is False


def test_cloudrun_dockerfile_and_deploy_script_required_l4_flags() -> None:
    dockerfile = (REPO_ROOT / "gpu_worker" / "Dockerfile.cloudrun").read_text(encoding="utf-8")
    deploy_sh = (REPO_ROOT / "scripts" / "deploy_cloudrun_gpu.sh").read_text(encoding="utf-8")

    assert "gpu_worker.cloudrun_server:app" in dockerfile
    assert "transformers==4.49.0" in dockerfile
    assert "torch==2.4.1" in dockerfile

    for required_flag in (
        "--gpu=1",
        "--gpu-type=nvidia-l4",
        "--cpu=4",
        "--memory=16Gi",
        "--no-gpu-zonal-redundancy",
        "--no-cpu-throttling",
        "--min-instances=0",
        "--concurrency=1",
        "--no-allow-unauthenticated",
        "--quiet",
    ):
        assert required_flag in deploy_sh, f"Missing required Cloud Run GPU flag: {required_flag}"
