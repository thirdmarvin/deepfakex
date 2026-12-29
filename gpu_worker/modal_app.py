"""Modal serverless GPU deployment for the DeepfakeX inference worker.

Deploy with:
    modal deploy gpu_worker/modal_app.py

Then point the main DeepfakeX API at the resulting URL:
    export DEEPFAKEX_GPU_BACKEND_URL="https://<your-modal-endpoint>"
"""

from __future__ import annotations

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install_from_requirements("requirements-gpu.txt")
    .add_local_dir("src/deepfakex", remote_path="/root/deepfakex")
    .add_local_dir("gpu_worker", remote_path="/root/gpu_worker")
)

app = modal.App("deepfakex-gpu-worker", image=image)
weights_vol = modal.Volume.from_name("deepfakex-weights", create_if_missing=True)


@app.function(
    gpu="L4",
    timeout=300,
    volumes={"/weights": weights_vol},
)
@modal.asgi_app()
def fastapi_app():
    import sys

    sys.path.insert(0, "/root")
    from gpu_worker.server import app as worker_app

    return worker_app
