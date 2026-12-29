"""Modal serverless GPU deployment for the DeepfakeX FTCN + AASIST inference worker.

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
REFS_DIR = "/opt/refs"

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
    )
    .run_commands(
        f"mkdir -p {REFS_DIR}",
        f"git clone --depth 1 https://github.com/clovaai/aasist.git {REFS_DIR}/aasist",
        f"git clone --depth 1 https://github.com/truemediaorg/ml-models.git {REFS_DIR}/ml-models",
    )
    .env(
        {
            "PYTHONPATH": "/root",
            "DEEPFAKEX_REFS_DIR": REFS_DIR,
            "AASIST_CHECKPOINT": f"{WEIGHTS_MOUNT}/aasist/AASIST.pth",
            "FTCN_CHECKPOINT": f"{WEIGHTS_MOUNT}/ftcn/ftcn_tt.pth",
            "YUNET_MODEL_PATH": f"{WEIGHTS_MOUNT}/yunet/face_detection_yunet_2023mar.onnx",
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
    """Download/copy FTCN + AASIST + YuNet checkpoints into /weights, verify non-empty sizes, and commit."""
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("deepfakex.sync_weights")

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from gpu_worker.adapters import sync_checkpoint

    weights_root = Path(WEIGHTS_MOUNT)
    refs_root = Path(REFS_DIR)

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

    weights_vol.commit()
    logger.info("Committed deepfakex-weights Modal Volume with %d verified checkpoints.", len(results))
    return {"volume": "deepfakex-weights", "checkpoints": results}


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
