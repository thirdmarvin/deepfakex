"""Google Cloud Run GPU (NVIDIA L4) FastAPI inference worker for DeepfakeX.

Key differences from gpu_worker/server.py (lazy Modal worker):
- Eagerly loads YuNet, FTCN+TT (ftcn_tt.pth), Wav2Vec2, and XLSR-SLS ONNX weights
  ONCE during container startup via FastAPI lifespan.
- Exposes GET /healthz returning HTTP 200 ONLY after all weights are loaded
  (HTTP 503 while warming up or if weight loading failed) for Cloud Run startup/readiness probes.
- Exposes POST /infer returning BOTH:
  1. `signals` ([video_face, audio_spectrogram, lip_sync]) compatible with
     `deepfakex.detectors.query_remote_gpu_backend`, AND
  2. Raw ML, C2PA provenance, modality_conflict, escalation_reason, verdict,
     operating_cutoff (0.55), and shadow_signals fields fully compatible with
     `deepfakex_forensic_report.v1`.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from deepfakex.calibration import calibrate_verdict
from deepfakex.detectors import analyze_compression_quality, analyze_lip_sync_cpu
from deepfakex.forensics import (
    compute_sha256,
    parse_ffprobe_metadata,
    resolve_git_commit,
    run_ffprobe,
)
from deepfakex.math_forensics import compute_math_forensics, is_math_telemetry_enabled
from deepfakex.provenance import inspect_provenance
from gpu_worker.adapters import (
    FTCNAdapter,
    Wav2Vec2VoiceAdapter,
    create_adapters_from_env,
)

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]

logger = logging.getLogger("deepfakex.cloudrun_gpu")

_STARTUP_STATE: dict[str, Any] = {
    "ready": False,
    "loading": False,
    "loaded_models": {
        "yunet": False,
        "ftcn_tt": False,
        "wav2vec2": False,
        "xlsr_sls": False,
    },
    "errors": {},
    "startup_elapsed_sec": None,
    "ftcn": None,
    "voice": None,
}


def _verify_yunet_on_startup() -> bool:
    """Verify YuNet ONNX file exists and instantiates via OpenCV FaceDetectorYN."""
    yunet_env = os.environ.get("YUNET_MODEL_PATH", "/weights/yunet/face_detection_yunet_2023mar.onnx").strip()
    yunet_path = Path(yunet_env).expanduser()
    if not yunet_path.is_file() or yunet_path.stat().st_size <= 0:
        raise FileNotFoundError(f"YuNet model missing or empty at {yunet_path}")
    import cv2  # type: ignore[import-not-found]

    if not hasattr(cv2, "FaceDetectorYN"):
        raise RuntimeError("OpenCV build does not include cv2.FaceDetectorYN.")
    detector = cv2.FaceDetectorYN.create(
        str(yunet_path),
        "",
        (320, 320),
        0.5,
        0.3,
        5000,
    )
    if detector is None:
        raise RuntimeError(f"cv2.FaceDetectorYN.create returned None for {yunet_path}")
    return True


def preload_all_weights() -> dict[str, Any]:
    """Eagerly load YuNet, FTCN+TT, Wav2Vec2, and XLSR-SLS weights once at startup."""
    t0 = time.monotonic()
    _STARTUP_STATE["loading"] = True
    _STARTUP_STATE["ready"] = False
    _STARTUP_STATE["errors"] = {}
    _STARTUP_STATE["loaded_models"] = {
        "yunet": False,
        "ftcn_tt": False,
        "wav2vec2": False,
        "xlsr_sls": False,
    }

    ftcn, voice = create_adapters_from_env()
    _STARTUP_STATE["ftcn"] = ftcn
    _STARTUP_STATE["voice"] = voice

    # 1. YuNet face detector
    try:
        _verify_yunet_on_startup()
        _STARTUP_STATE["loaded_models"]["yunet"] = True
    except Exception as exc:  # noqa: BLE001
        _STARTUP_STATE["errors"]["yunet"] = str(exc)
        logger.error("Startup YuNet load failed: %s", exc)

    # 2. FTCN+TT (ftcn_tt.pth)
    try:
        ftcn_model = ftcn._load_model()  # noqa: SLF001
        if ftcn_model is None:
            raise RuntimeError(getattr(ftcn, "_load_error", None) or "FTCN model returned None")
        _STARTUP_STATE["loaded_models"]["ftcn_tt"] = True
    except Exception as exc:  # noqa: BLE001
        _STARTUP_STATE["errors"]["ftcn_tt"] = str(exc)
        logger.error("Startup FTCN+TT load failed: %s", exc)

    # 3. Wav2Vec2 primary voice model
    try:
        w2v_model = voice._load_model()  # noqa: SLF001
        if w2v_model is None:
            raise RuntimeError(getattr(voice, "_load_error", None) or "Wav2Vec2 model returned None")
        _STARTUP_STATE["loaded_models"]["wav2vec2"] = True
    except Exception as exc:  # noqa: BLE001
        _STARTUP_STATE["errors"]["wav2vec2"] = str(exc)
        logger.error("Startup Wav2Vec2 load failed: %s", exc)

    # 4. XLSR-SLS ONNX secondary voice model
    try:
        xlsr_adapter = getattr(voice, "xlsr_sls", None)
        if xlsr_adapter is None:
            raise RuntimeError("XLSR-SLS adapter not configured")
        sess = xlsr_adapter._load_session()  # noqa: SLF001
        if sess is None:
            raise RuntimeError(getattr(xlsr_adapter, "_load_error", None) or "XLSR-SLS session returned None")
        _STARTUP_STATE["loaded_models"]["xlsr_sls"] = True
    except Exception as exc:  # noqa: BLE001
        _STARTUP_STATE["errors"]["xlsr_sls"] = str(exc)
        logger.error("Startup XLSR-SLS load failed: %s", exc)

    all_loaded = all(_STARTUP_STATE["loaded_models"].values())
    _STARTUP_STATE["ready"] = all_loaded
    _STARTUP_STATE["loading"] = False
    _STARTUP_STATE["startup_elapsed_sec"] = round(time.monotonic() - t0, 2)
    logger.info(
        "Cloud Run GPU startup preload complete: ready=%s elapsed=%.2fs models=%s",
        all_loaded,
        _STARTUP_STATE["startup_elapsed_sec"],
        _STARTUP_STATE["loaded_models"],
    )
    return _STARTUP_STATE


def _get_loaded_adapters() -> tuple[FTCNAdapter, Wav2Vec2VoiceAdapter]:
    ftcn = _STARTUP_STATE.get("ftcn")
    voice = _STARTUP_STATE.get("voice")
    if ftcn is None or voice is None:
        ftcn, voice = create_adapters_from_env()
        _STARTUP_STATE["ftcn"] = ftcn
        _STARTUP_STATE["voice"] = voice
    return ftcn, voice


def _verify_auth(authorization: str | None) -> None:
    expected = os.environ.get("DEEPFAKEX_GPU_BACKEND_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or authorization.strip() != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Invalid or missing worker bearer token.")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    skip_warmup = os.environ.get("DEEPFAKEX_SKIP_STARTUP_WARMUP", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if not skip_warmup:
        preload_all_weights()
    yield


app = FastAPI(
    title="DeepfakeX Cloud Run GPU Worker (NVIDIA L4)",
    version="0.4.0",
    lifespan=_lifespan,
)


def _health_payload() -> dict[str, Any]:
    cuda_available = bool(torch and torch.cuda.is_available())
    device = "cuda" if cuda_available else "cpu"
    gpu_name = None
    if cuda_available and torch is not None:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            gpu_name = None
    return {
        "status": "ok" if _STARTUP_STATE["ready"] else ("loading" if _STARTUP_STATE["loading"] else "not_ready"),
        "service": "deepfakex-cloudrun-gpu-worker",
        "git_commit": resolve_git_commit(),
        "ready": bool(_STARTUP_STATE["ready"]),
        "device": device,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "startup_elapsed_sec": _STARTUP_STATE["startup_elapsed_sec"],
        "loaded_models": dict(_STARTUP_STATE["loaded_models"]),
        "errors": dict(_STARTUP_STATE["errors"]),
    }


@app.get("/healthz")
def healthz() -> JSONResponse:
    """Cloud Run startup/readiness probe: returns HTTP 200 ONLY after weights are loaded."""
    payload = _health_payload()
    status_code = 200 if payload["ready"] else 503
    return JSONResponse(status_code=status_code, content=payload)


@app.get("/health")
def health() -> JSONResponse:
    """Alias for /healthz."""
    return healthz()


@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Run full GPU inference + C2PA provenance + calibrated verdict compatible with deepfakex_forensic_report.v1."""
    _verify_auth(authorization)
    if not _STARTUP_STATE["ready"] and os.environ.get("DEEPFAKEX_ALLOW_UNREADY_INFER", "0") != "1":
        raise HTTPException(
            status_code=503,
            detail="GPU worker weights are still loading or failed startup initialization.",
        )

    filename = Path(file.filename or "clip.mp4").name
    suffix = Path(filename).suffix or ".mp4"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await file.read(1024 * 1024):
                tmp.write(chunk)

        if tmp_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        sha256 = compute_sha256(tmp_path)
        raw = run_ffprobe(tmp_path)
        media = parse_ffprobe_metadata(raw, include_raw=False)
        provenance = inspect_provenance(tmp_path, media)
        comp_sig = analyze_compression_quality(media)

        ftcn, voice = _get_loaded_adapters()
        video_sig, frames = ftcn.infer(tmp_path, media)
        audio_sig, pcm = voice.infer(tmp_path, media)
        lip_sig = analyze_lip_sync_cpu(frames, pcm)

        all_signals = [comp_sig, video_sig, audio_sig, lip_sig]
        verdict = calibrate_verdict(provenance, all_signals)

        shadow_signals: dict[str, Any] = {}
        if is_math_telemetry_enabled():
            try:
                shadow_signals["math_forensics"] = compute_math_forensics(
                    provenance=provenance,
                    signals=all_signals,
                    verdict=verdict,
                    file_path=tmp_path,
                    media=media,
                )
            except Exception:  # noqa: BLE001
                pass

        cuda_available = bool(torch and torch.cuda.is_available())
        device = "cuda" if cuda_available else "cpu"
        v0 = media.video_streams[0] if media.video_streams else None
        resolution = f"{v0.width}x{v0.height}" if (v0 and v0.width and v0.height) else None
        vfm = video_sig.metrics or {}
        aum = audio_sig.metrics or {}

        verdict_dict = verdict.model_dump()
        verdict_dict["fused_fake_probability"] = verdict.calibration.fused_fake_probability

        return {
            "schema_version": "deepfakex_forensic_report.v1",
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": device,
            "git_commit": resolve_git_commit(),
            "calibration_status": verdict.calibration.calibration_status,
            "overlay_source": (
                "SERVER_VERIFIED"
                if vfm.get("overlay_source") == "SERVER_VERIFIED"
                else "CLIENT_PREVIEW_UNVERIFIED"
            ),
            "quality_floor_code": verdict.calibration.quality_floor_code,
            "file": {
                "filename": filename,
                "size_bytes": tmp_path.stat().st_size,
                "server_sha256": sha256,
            },
            "media_metadata": {
                "duration_sec": media.duration_sec,
                "fps_native": v0.fps if v0 else None,
                "resolution": resolution,
                "has_audio_stream": len(media.audio_streams) > 0,
            },
            "model_provenance": {
                "checkpoint": vfm.get("checkpoint") or aum.get("checkpoint"),
                "weights_loaded_keys": vfm.get("weights_loaded_keys"),
                "weights_total_keys": vfm.get("weights_total_keys"),
                "video_backend": video_sig.backend,
                "audio_backend": audio_sig.backend,
                "alignment_mode": vfm.get("alignment_mode"),
            },
            "operating_cutoff": verdict.calibration.inconclusive_upper,
            "modality_conflict": verdict.calibration.modality_conflict,
            "escalation_reason": verdict.calibration.escalation_reason,
            "c2pa_ai_generator": provenance.c2pa_ai_generator,
            "clip_windows": vfm.get("clip_windows") or [],
            "verdict": verdict_dict,
            "provenance": provenance.model_dump(),
            # Keep `signals` to [video_face, audio_spectrogram, lip_sync] for direct
            # compatibility with deepfakex.detectors.query_remote_gpu_backend
            "signals": [
                video_sig.model_dump(),
                audio_sig.model_dump(),
                lip_sig.model_dump(),
            ],
            "compression_quality": comp_sig.model_dump(),
            "shadow_signals": shadow_signals,
        }
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
