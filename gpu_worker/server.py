"""Pluggable GPU inference worker (/health, /infer) for Modal, RunPod, or Cloud Run GPU.

Matches the exact JSON contract expected by deepfakex.detectors.query_remote_gpu_backend:
POST /infer (multipart file) -> {"device": ..., "signals": [DetectorSignal, ...]}

Explicit backend labeling:
- Active Modal GPU models: modal_gpu:cuda:ftcn_tt, modal_gpu:cuda:aasist
- Local CPU fallback when checkpoints/PyTorch are absent: cpu_forensic_baseline
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, UploadFile

from deepfakex.detectors import analyze_lip_sync_cpu
from deepfakex.forensics import parse_ffprobe_metadata, run_ffprobe
from gpu_worker.adapters import (
    AASISTAdapter,
    FTCNAdapter,
    create_adapters_from_env,
)

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]

app = FastAPI(title="DeepfakeX GPU Inference Worker", version="0.3.0")

_ADAPTER_CACHE: dict[str, Any] = {}


def _get_adapters() -> tuple[FTCNAdapter, AASISTAdapter]:
    cache_key = (
        os.environ.get("DEEPFAKEX_REFS_DIR", ""),
        os.environ.get("FTCN_CHECKPOINT", ""),
        os.environ.get("AASIST_CHECKPOINT", ""),
    )
    if _ADAPTER_CACHE.get("key") != cache_key:
        ftcn, aasist = create_adapters_from_env()
        _ADAPTER_CACHE["key"] = cache_key
        _ADAPTER_CACHE["ftcn"] = ftcn
        _ADAPTER_CACHE["aasist"] = aasist
    return _ADAPTER_CACHE["ftcn"], _ADAPTER_CACHE["aasist"]


def _worker_capabilities() -> dict[str, Any]:
    ftcn, aasist = _get_adapters()
    refs_dir = Path(os.environ.get("DEEPFAKEX_REFS_DIR", "")).expanduser()
    lipinc_ckpt = os.environ.get("LIPINC_CHECKPOINT", "").strip()
    saraab_repo = os.environ.get("SARAAB_MODEL_ID", "").strip()

    cuda_available = bool(torch and torch.cuda.is_available())
    device = "cuda" if cuda_available else "cpu"
    return {
        "torch_installed": torch is not None,
        "cuda_available": cuda_available,
        "device": device,
        "refs_dir_exists": bool(str(refs_dir) and refs_dir.is_dir()),
        "models": {
            "ftcn_ready": ftcn.is_ready(),
            "aasist_ready": aasist.is_ready(),
            "lipinc_ready": bool(lipinc_ckpt and Path(lipinc_ckpt).is_file()),
            "saraab_configured": bool(saraab_repo),
        },
        "backends": {
            "video_face": ftcn.backend_label if ftcn.is_ready() else "cpu_forensic_baseline",
            "audio_spectrogram": (
                aasist.backend_label if aasist.is_ready() else "cpu_forensic_baseline"
            ),
            "lip_sync": "cpu_forensic_baseline",
        },
    }


def _verify_auth(authorization: str | None) -> None:
    expected = os.environ.get("DEEPFAKEX_GPU_BACKEND_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or authorization.strip() != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Invalid or missing worker bearer token.")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "deepfakex-gpu-worker", **_worker_capabilities()}


@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _verify_auth(authorization)
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await file.read(1024 * 1024):
                tmp.write(chunk)

        raw = run_ffprobe(tmp_path)
        media = parse_ffprobe_metadata(raw, include_raw=False)
        caps = _worker_capabilities()
        device = caps["device"]

        ftcn, aasist = _get_adapters()
        video_sig, frames = ftcn.infer(tmp_path, media)
        audio_sig, pcm = aasist.infer(tmp_path, media)
        lip_sig = analyze_lip_sync_cpu(frames, pcm)

        return {
            "device": device,
            "signals": [
                video_sig.model_dump(),
                audio_sig.model_dump(),
                lip_sig.model_dump(),
            ],
        }
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
