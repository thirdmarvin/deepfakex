"""Modal CPU-only HTTPS web deployment for the DeepfakeX UI + API gateway.

Deploys to:
    https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run

Deploy with:
    modal deploy web_app/modal_web.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

DEFAULT_GPU_WORKER_URL = (
    "https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run"
)


def _resolve_deploy_git_commit() -> str:
    env_commit = os.environ.get("DEEPFAKEX_GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


ACTIVE_GPU_WORKER_URL = (
    os.environ.get("DEEPFAKEX_WORKER_URL", "").strip()
    or os.environ.get("DEEPFAKEX_GPU_BACKEND_URL", "").strip()
    or DEFAULT_GPU_WORKER_URL
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install_from_requirements("requirements.txt")
    .env(
        {
            "PYTHONPATH": "/root",
            "DEEPFAKEX_GIT_COMMIT": _resolve_deploy_git_commit(),
            "DEEPFAKEX_ENABLE_MATH_TELEMETRY": os.environ.get(
                "DEEPFAKEX_ENABLE_MATH_TELEMETRY", "1"
            ),
            "DEEPFAKEX_OUTPUTS_DIR": "/tmp/deepfakex_outputs",
            "DEEPFAKEX_WORKER_URL": ACTIVE_GPU_WORKER_URL,
            "DEEPFAKEX_GPU_BACKEND_URL": ACTIVE_GPU_WORKER_URL,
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
