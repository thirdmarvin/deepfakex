"""FastAPI service for DeepfakeX (/health, /analyze, /analyze-chunk, and /ws/triage)."""

from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse

from deepfakex import __version__
from deepfakex.detectors import GPUBackendError, is_gpu_backend_configured
from deepfakex.forensics import FFprobeError, analyze_media_file, resolve_git_commit
from deepfakex.provenance import is_c2pa_sdk_available
from deepfakex.schemas import AnalysisDossier, HealthResponse
from deepfakex.triage import ChunkTriageResult, triage_chunk_file

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"
MAX_UPLOAD_BYTES = int(os.environ.get("DEEPFAKEX_MAX_UPLOAD_BYTES", str(250 * 1024 * 1024)))
MAX_CHUNK_BYTES = int(os.environ.get("DEEPFAKEX_MAX_CHUNK_BYTES", str(25 * 1024 * 1024)))


def get_outputs_dir() -> Path:
    configured = os.environ.get("DEEPFAKEX_OUTPUTS_DIR")
    outputs_dir = Path(configured) if configured else DEFAULT_REPO_ROOT / "outputs"
    try:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        return outputs_dir
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "deepfakex_outputs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


app = FastAPI(
    title="DeepfakeX Forensics API",
    description=(
        "Standalone dual-mode deepfake detection & provenance service. "
        "Supports full-file evidence dossiers (/analyze) and 3-7s authorized live chunk "
        "triage badges (/analyze-chunk, /ws/triage)."
    ),
    version=__version__,
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    if not STATIC_INDEX_HTML.is_file():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return FileResponse(STATIC_INDEX_HTML, media_type="text/html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ffprobe_path = shutil.which("ffprobe")
    outputs_dir = get_outputs_dir()
    return HealthResponse(
        status="ok" if ffprobe_path else "degraded",
        version=__version__,
        phase=3,
        git_commit=resolve_git_commit(),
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
    except GPUBackendError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/analyze-chunk", response_model=ChunkTriageResult)
async def analyze_chunk(
    file: UploadFile = File(..., description="3-7s media chunk from an authorized stream"),
    stream_id: str = Query(default="default-stream", description="Authorized stream identifier"),
    chunk_index: int = Query(default=0, ge=0, description="Zero-based chunk sequence index"),
    source_type: Literal["webrtc", "meeting", "replay", "upload"] = Query(
        default="replay",
        description="Authorized stream source type",
    ),
    authorized_stream: bool = Query(
        default=True,
        description="Must be true; user-initiated authorized streams only",
    ),
) -> ChunkTriageResult:
    if not authorized_stream:
        raise HTTPException(
            status_code=403,
            detail="Live chunk triage is restricted to user-initiated authorized streams only.",
        )

    filename = Path(file.filename or "chunk.mp4").name
    suffix = Path(filename).suffix or ".mp4"

    tmp_path: Path | None = None
    try:
        total_bytes = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while block := await file.read(512 * 1024):
                total_bytes += len(block)
                if total_bytes > MAX_CHUNK_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Chunk exceeds limit of {MAX_CHUNK_BYTES} bytes.",
                    )
                tmp.write(block)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded chunk is empty.")

        return triage_chunk_file(
            file_path=tmp_path,
            stream_id=stream_id,
            chunk_index=chunk_index,
            source_type=source_type,
            authorized_stream=authorized_stream,
        )
    except FFprobeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GPUBackendError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.websocket("/ws/triage")
async def ws_triage(websocket: WebSocket) -> None:
    """WebSocket endpoint for 3-7s authorized stream chunks.

    Clients send JSON messages:
    {
      "stream_id": "meet-123",
      "chunk_index": 0,
      "source_type": "webrtc",
      "authorized_stream": true,
      "filename": "chunk_000.mp4",
      "data_b64": "<base64-encoded media bytes>"
    }
    """
    await websocket.accept()
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_json({"error": "Invalid JSON payload."})
                continue

            if not msg.get("authorized_stream", False):
                await websocket.send_json(
                    {
                        "error": (
                            "Live chunk triage is restricted to user-initiated "
                            "authorized streams (set authorized_stream=true)."
                        )
                    }
                )
                continue

            data_b64 = msg.get("data_b64")
            if not data_b64 or not isinstance(data_b64, str):
                await websocket.send_json({"error": "Missing base64 media field 'data_b64'."})
                continue

            try:
                payload_bytes = base64.b64decode(data_b64, validate=True)
            except Exception:  # noqa: BLE001
                await websocket.send_json({"error": "Invalid base64 encoding in 'data_b64'."})
                continue

            if len(payload_bytes) == 0 or len(payload_bytes) > MAX_CHUNK_BYTES:
                await websocket.send_json(
                    {"error": f"Chunk size must be between 1 and {MAX_CHUNK_BYTES} bytes."}
                )
                continue

            filename = Path(str(msg.get("filename") or "chunk.mp4")).name
            suffix = Path(filename).suffix or ".mp4"
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp_path = Path(tmp.name)
                    tmp.write(payload_bytes)

                result = triage_chunk_file(
                    file_path=tmp_path,
                    stream_id=str(msg.get("stream_id") or "ws-stream"),
                    chunk_index=int(msg.get("chunk_index") or 0),
                    source_type=msg.get("source_type") or "webrtc",
                    authorized_stream=True,
                )
                await websocket.send_json(json.loads(result.model_dump_json()))
            except (FFprobeError, ValueError) as exc:
                await websocket.send_json({"error": str(exc)})
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
    except WebSocketDisconnect:
        return
