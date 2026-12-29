"""FastAPI service for DeepfakeX Phase 2 (/health and /analyze)."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from deepfakex import __version__
from deepfakex.detectors import is_gpu_backend_configured
from deepfakex.forensics import FFprobeError, analyze_media_file
from deepfakex.provenance import is_c2pa_sdk_available
from deepfakex.schemas import AnalysisDossier, HealthResponse

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD_BYTES = int(os.environ.get("DEEPFAKEX_MAX_UPLOAD_BYTES", str(250 * 1024 * 1024)))


def get_outputs_dir() -> Path:
    configured = os.environ.get("DEEPFAKEX_OUTPUTS_DIR")
    outputs_dir = Path(configured) if configured else DEFAULT_REPO_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    return outputs_dir


app = FastAPI(
    title="DeepfakeX Forensics API",
    description=(
        "Standalone dual-mode deepfake detection & provenance service. "
        "Phase 2 provides SHA-256 hashing, ffprobe media inspection, C2PA/metadata provenance, "
        "forensic signal extraction (CPU baseline + GPU backend hook), and calibrated verdicts."
    ),
    version=__version__,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ffprobe_path = shutil.which("ffprobe")
    outputs_dir = get_outputs_dir()
    return HealthResponse(
        status="ok" if ffprobe_path else "degraded",
        version=__version__,
        ffprobe_available=bool(ffprobe_path),
        ffprobe_path=ffprobe_path,
        c2pa_available=is_c2pa_sdk_available(),
        gpu_backend_configured=is_gpu_backend_configured(),
        outputs_dir=str(outputs_dir),
    )


@app.post("/analyze", response_model=AnalysisDossier)
async def analyze(
    file: UploadFile = File(..., description="Video, audio, or image file to inspect"),
    save_dossier: bool = Query(
        default=True,
        description="Persist the JSON dossier into the outputs/ directory",
    ),
    include_raw: bool = Query(
        default=False,
        description="Include raw ffprobe JSON inside media.raw_ffprobe",
    ),
) -> AnalysisDossier:
    filename = Path(file.filename or "upload.bin").name
    suffix = Path(filename).suffix or ".bin"

    tmp_path: Path | None = None
    try:
        total_bytes = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds limit of {MAX_UPLOAD_BYTES} bytes.",
                    )
                tmp.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        dossier = analyze_media_file(
            file_path=tmp_path,
            original_filename=filename,
            content_type=file.content_type,
            include_raw_ffprobe=include_raw,
        )

        if save_dossier:
            outputs_dir = get_outputs_dir()
            out_file = outputs_dir / f"{dossier.sha256[:12]}_{dossier.dossier_id}.json"
            dossier.saved_to = str(out_file)
            out_file.write_text(dossier.model_dump_json(indent=2), encoding="utf-8")

        return dossier
    except FFprobeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
