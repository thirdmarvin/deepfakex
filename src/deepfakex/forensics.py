"""Core forensic pipeline: SHA-256 hashing, ffprobe metadata, provenance, detectors, and calibration."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from deepfakex.calibration import calibrate_verdict
from deepfakex.detectors import run_detectors
from deepfakex.math_forensics import compute_math_forensics, is_math_telemetry_enabled
from deepfakex.provenance import inspect_provenance
from deepfakex.schemas import AnalysisDossier, ContainerMetadata, StreamSummary


class FFprobeError(RuntimeError):
    """Raised when ffprobe is missing or fails to inspect a media file."""


def resolve_ffprobe(ffprobe_bin: str | None = None) -> str:
    """Locate the ffprobe executable or raise FFprobeError."""
    candidate = ffprobe_bin or shutil.which("ffprobe")
    if not candidate:
        raise FFprobeError(
            "ffprobe was not found on PATH. Install FFmpeg (which bundles ffprobe) "
            "and ensure it is available on PATH."
        )
    return candidate


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_int(value: Any) -> int | None:
    if value is None or value == "" or value == "N/A":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    if value is None or value == "" or value == "N/A":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_fps(stream: dict[str, Any]) -> float | None:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = stream.get(key)
        if not raw or raw in ("0/0", "N/A"):
            continue
        if "/" in str(raw):
            num_s, den_s = str(raw).split("/", 1)
            num = _safe_float(num_s)
            den = _safe_float(den_s)
            if num is not None and den not in (None, 0.0):
                return round(num / den, 4)
        else:
            val = _safe_float(raw)
            if val is not None and val > 0:
                return round(val, 4)
    return None


def _normalize_tags(raw_tags: Any) -> dict[str, str]:
    if not isinstance(raw_tags, dict):
        return {}
    return {str(k): str(v) for k, v in raw_tags.items()}


def run_ffprobe(
    file_path: Path,
    ffprobe_bin: str | None = None,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Run ffprobe on file_path and return the parsed JSON dictionary."""
    executable = resolve_ffprobe(ffprobe_bin)
    cmd = [
        executable,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FFprobeError(f"ffprobe timed out after {timeout_sec}s") from exc
    except OSError as exc:
        raise FFprobeError(f"Failed to launch ffprobe: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "unknown ffprobe error").strip()
        raise FFprobeError(f"ffprobe exited with code {proc.returncode}: {detail}")

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FFprobeError(f"ffprobe returned invalid JSON: {exc}") from exc


def parse_ffprobe_metadata(
    raw: dict[str, Any],
    include_raw: bool = False,
) -> ContainerMetadata:
    """Convert raw ffprobe JSON into a structured ContainerMetadata model."""
    fmt = raw.get("format") or {}
    raw_streams = raw.get("streams") or []

    video_streams: list[StreamSummary] = []
    audio_streams: list[StreamSummary] = []
    other_streams: list[StreamSummary] = []

    for idx, stream in enumerate(raw_streams):
        codec_type = str(stream.get("codec_type") or "unknown")
        summary = StreamSummary(
            index=_safe_int(stream.get("index")) if stream.get("index") is not None else idx,
            codec_type=codec_type,
            codec_name=stream.get("codec_name"),
            codec_long_name=stream.get("codec_long_name"),
            profile=stream.get("profile"),
            width=_safe_int(stream.get("width")),
            height=_safe_int(stream.get("height")),
            pix_fmt=stream.get("pix_fmt"),
            fps=_parse_fps(stream) if codec_type == "video" else None,
            sample_rate=_safe_int(stream.get("sample_rate")),
            channels=_safe_int(stream.get("channels")),
            channel_layout=stream.get("channel_layout"),
            bit_rate=_safe_int(stream.get("bit_rate")),
            duration_sec=_safe_float(stream.get("duration")),
            nb_frames=_safe_int(stream.get("nb_frames")),
            tags=_normalize_tags(stream.get("tags")),
        )
        if codec_type == "video":
            video_streams.append(summary)
        elif codec_type == "audio":
            audio_streams.append(summary)
        else:
            other_streams.append(summary)

    return ContainerMetadata(
        format_name=fmt.get("format_name"),
        format_long_name=fmt.get("format_long_name"),
        duration_sec=_safe_float(fmt.get("duration")),
        size_bytes=_safe_int(fmt.get("size")),
        bit_rate=_safe_int(fmt.get("bit_rate")),
        nb_streams=_safe_int(fmt.get("nb_streams")) or len(raw_streams),
        tags=_normalize_tags(fmt.get("tags")),
        video_streams=video_streams,
        audio_streams=audio_streams,
        other_streams=other_streams,
        raw_ffprobe=raw if include_raw else None,
    )


def resolve_git_commit() -> str:
    """Return short git commit hash from DEEPFAKEX_GIT_COMMIT env var or local git repo."""
    import os

    env_commit = os.getenv("DEEPFAKEX_GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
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


def analyze_media_file(
    file_path: Path,
    original_filename: str | None = None,
    content_type: str | None = None,
    include_raw_ffprobe: bool = False,
    ffprobe_bin: str | None = None,
    ffmpeg_bin: str | None = None,
) -> AnalysisDossier:
    """Run full Phase 2 analysis: SHA-256, ffprobe, C2PA/metadata provenance, detectors, calibration."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Media file not found: {file_path}")

    sha256 = compute_sha256(file_path)
    raw = run_ffprobe(file_path, ffprobe_bin=ffprobe_bin)
    media = parse_ffprobe_metadata(raw, include_raw=include_raw_ffprobe)
    provenance = inspect_provenance(file_path, media)
    signals = run_detectors(file_path, media, ffmpeg_bin=ffmpeg_bin)
    verdict = calibrate_verdict(provenance, signals)

    shadow_signals: dict[str, Any] = {}
    if is_math_telemetry_enabled():
        try:
            shadow_signals["math_forensics"] = compute_math_forensics(
                provenance=provenance,
                signals=signals,
                verdict=verdict,
                file_path=file_path,
                media=media,
                ffmpeg_bin=ffmpeg_bin,
            )
        except Exception:
            # Shadow telemetry must never fail or alter the primary forensic dossier
            pass

    return AnalysisDossier(
        dossier_id=uuid.uuid4().hex[:12],
        analyzed_at_utc=datetime.now(timezone.utc),
        git_commit=resolve_git_commit(),
        filename=original_filename or file_path.name,
        content_type=content_type,
        size_bytes=file_path.stat().st_size,
        sha256=sha256,
        media=media,
        provenance=provenance,
        signals=signals,
        verdict=verdict,
        shadow_signals=shadow_signals,
    )
