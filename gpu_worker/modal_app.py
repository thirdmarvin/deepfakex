"""Modal serverless GPU deployment for the DeepfakeX FTCN + Wav2Vec2/XLSR-SLS inference worker.

One-time checkpoint sync into the persistent Modal Volume:
    modal run gpu_worker/modal_app.py::sync_weights

Deploy the ASGI GPU worker:
    modal deploy gpu_worker/modal_app.py

Then point the local DeepfakeX API at the Modal URL:
    $env:DEEPFAKEX_GPU_BACKEND_URL="https://<your-modal-endpoint>"
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import modal

WEIGHTS_MOUNT = "/weights"
HF_CACHE_DIR = f"{WEIGHTS_MOUNT}/hf_cache"
REFS_DIR = "/opt/refs"
WAV2VEC2_VOICE_MODEL = "garystafford/wav2vec2-deepfake-voice-detector"
XLSR_SLS_MODEL = "SpeechAntiSpoofingBenchmarks/XLSR-SLS"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.4.1",
        "torchvision==0.19.1",
        "torchaudio==2.4.1",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "fastapi>=0.115.0,<1.0.0",
        "uvicorn[standard]>=0.32.0,<1.0.0",
        "python-multipart>=0.0.12,<1.0.0",
        "pydantic>=2.9.0,<3.0.0",
        "httpx>=0.27.0,<1.0.0",
        "numpy>=2.0.0,<3.0.0",
        "c2pa-python>=0.30.0,<1.0.0",
        "einops>=0.8.0",
        "fvcore>=0.1.5",
        "iopath>=0.1.10",
        "yacs>=0.1.8",
        "six>=1.16.0",
        "simplejson>=3.19.0",
        "psutil>=5.9.0",
        "termcolor>=2.4.0",
        "matplotlib>=3.9.0",
        "scikit-learn>=1.5.0",
        "tqdm>=4.66.0",
        "opencv-python-headless>=4.10.0",
        "soundfile>=0.12.1",
        "pyyaml>=6.0.2",
        "timm>=1.0.0",
        "transformers>=4.46.0",
        "huggingface_hub>=0.26.0",
        "onnxruntime>=1.19.0",
    )
    .run_commands(
        f"mkdir -p {REFS_DIR}",
        f"git clone --depth 1 https://github.com/clovaai/aasist.git {REFS_DIR}/aasist",
        f"git clone --depth 1 https://github.com/truemediaorg/ml-models.git {REFS_DIR}/ml-models",
    )
    .env(
        {
            "PYTHONPATH": "/root",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
            "HF_HOME": HF_CACHE_DIR,
            "DEEPFAKEX_REFS_DIR": REFS_DIR,
            "AASIST_CHECKPOINT": f"{WEIGHTS_MOUNT}/aasist/AASIST.pth",
            "FTCN_CHECKPOINT": f"{WEIGHTS_MOUNT}/ftcn/ftcn_tt.pth",
            "YUNET_MODEL_PATH": f"{WEIGHTS_MOUNT}/yunet/face_detection_yunet_2023mar.onnx",
            "WAV2VEC2_VOICE_MODEL": WAV2VEC2_VOICE_MODEL,
            "WAV2VEC2_CACHE_DIR": HF_CACHE_DIR,
            "XLSR_SLS_MODEL": XLSR_SLS_MODEL,
            "VOICE_ENSEMBLE_PRIMARY_WEIGHT": "0.75",
        }
    )
    .add_local_dir("src/deepfakex", remote_path="/root/deepfakex")
    .add_local_dir("gpu_worker", remote_path="/root/gpu_worker")
)

app = modal.App("deepfakex-gpu-worker", image=image)
weights_vol = modal.Volume.from_name("deepfakex-weights", create_if_missing=True)


@app.function(
    volumes={WEIGHTS_MOUNT: weights_vol},
    timeout=600,
)
def sync_weights(force: bool = False) -> dict[str, Any]:
    """Sync FTCN, YuNet, legacy AASIST, Wav2Vec2, and XLSR-SLS ONNX into /weights, verify non-empty sizes, and commit."""
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("deepfakex.sync_weights")

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from gpu_worker.adapters import sync_checkpoint, sync_hf_repo

    weights_root = Path(WEIGHTS_MOUNT)
    refs_root = Path(REFS_DIR)
    hf_cache_root = Path(HF_CACHE_DIR)

    results: list[dict[str, Any]] = []
    for name in ("aasist", "aasist_l", "ftcn_tt", "yunet"):
        info = sync_checkpoint(name, weights_root=weights_root, refs_dir=refs_root, force=force)
        size_bytes = int(info["size_bytes"])
        if size_bytes <= 0:
            raise RuntimeError(f"Checkpoint {name} is empty ({size_bytes} bytes).")
        logger.info(
            "Checkpoint %s (%s): %d bytes (%.2f MB) at %s",
            name,
            info["status"],
            size_bytes,
            size_bytes / (1024 * 1024),
            info["path"],
        )
        results.append(info)

    hf_repos: list[dict[str, Any]] = [
        sync_hf_repo(WAV2VEC2_VOICE_MODEL, cache_dir=hf_cache_root),
        sync_hf_repo(
            XLSR_SLS_MODEL,
            cache_dir=hf_cache_root,
            allow_patterns=["*.onnx", "*.onnx_data", "*.json", "*.yaml"],
        ),
    ]
    for info in hf_repos:
        logger.info(
            "HF model %s (%d files): %.2f MB at %s",
            info["name"],
            info["file_count"],
            info["size_bytes"] / (1024 * 1024),
            info["path"],
        )

    weights_vol.commit()
    logger.info(
        "Committed deepfakex-weights Modal Volume with %d checkpoints and %d HF repos.",
        len(results),
        len(hf_repos),
    )
    return {"volume": "deepfakex-weights", "checkpoints": results, "hf_repos": hf_repos}


@app.function(
    gpu=["L4", "T4", "A10G", "A100-40GB"],
    timeout=300,
    scaledown_window=180,
    volumes={WEIGHTS_MOUNT: weights_vol},
)
@modal.asgi_app()
def fastapi_app():
    import sys

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from gpu_worker.server import app as worker_app

    return worker_app
