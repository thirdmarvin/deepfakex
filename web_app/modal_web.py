"""Modal CPU-only HTTPS web deployment for the DeepfakeX UI + API gateway.

Deploys to:
    https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run

Deploy with:
    modal deploy web_app/modal_web.py
"""

from __future__ import annotations

import os

import modal

DEFAULT_GPU_WORKER_URL = (
    "https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run"
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install_from_requirements("requirements.txt")
    .env(
        {
            "PYTHONPATH": "/root",
            "DEEPFAKEX_OUTPUTS_DIR": "/tmp/deepfakex_outputs",
            "DEEPFAKEX_GPU_BACKEND_URL": os.environ.get(
                "DEEPFAKEX_GPU_BACKEND_URL", DEFAULT_GPU_WORKER_URL
            ),
            "DEEPFAKEX_GPU_TIMEOUT_SEC": os.environ.get(
                "DEEPFAKEX_GPU_TIMEOUT_SEC", "240"
            ),
        }
    )
    .add_local_dir("src/deepfakex", remote_path="/root/deepfakex")
)

app = modal.App("deepfakex-web", image=image)


@app.function(
    timeout=300,
    scaledown_window=180,
)
@modal.asgi_app()
def fastapi_app():
    import sys

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from deepfakex.app import app as web_app

    return web_app
