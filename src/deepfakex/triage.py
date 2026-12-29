"""Phase 3 live chunk triage (3-7s authorized streams) separated from full evidence dossiers."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from deepfakex.calibration import calibrate_verdict
from deepfakex.detectors import run_detectors
from deepfakex.forensics import compute_sha256, parse_ffprobe_metadata, run_ffprobe
from deepfakex.provenance import inspect_provenance
from deepfakex.schemas import DetectorSignal

TriageBadge = Literal[
    "green_clear",
    "amber_review",
    "red_alert",
    "inconclusive_compressed",
]

RECOMMENDED_MIN_CHUNK_SEC = 3.0
RECOMMENDED_MAX_CHUNK_SEC = 7.0


class ChunkTriageResult(BaseModel):
    """Lightweight real-time triage badge for a 3-7s authorized stream chunk.

    Intentionally distinct from a post-call full-file AnalysisDossier: triage badges
    are fast operational signals and must be followed by full-file /analyze for evidence.
    """

    triage_id: str
    analyzed_at_utc: datetime
    mode: Literal["live_chunk"] = "live_chunk"
    stream_id: str
    chunk_index: int
    source_type: Literal["webrtc", "meeting", "replay", "upload"] = "replay"
    authorized_stream: bool = True
    duration_sec: float | None = None
    within_target_window: bool = True
    sha256: str
    badge: TriageBadge
    fused_fake_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    compression_degraded: bool = False
    escalation_recommended: bool = False
    summary: str
    signals: list[DetectorSignal] = Field(default_factory=list)


def _map_verdict_to_badge(
    label: str,
    band: str,
    compression_degraded: bool,
) -> tuple[TriageBadge, bool]:
    if label == "likely_fake":
        if band == "fake_high":
            return "red_alert", True
        return "amber_review", True
    if label == "likely_real":
        return "green_clear", False
    if compression_degraded:
        return "inconclusive_compressed", False
    return "amber_review", False


def triage_chunk_file(
    file_path: Path,
    stream_id: str = "default-stream",
    chunk_index: int = 0,
    source_type: Literal["webrtc", "meeting", "replay", "upload"] = "replay",
    authorized_stream: bool = True,
    ffprobe_bin: str | None = None,
    ffmpeg_bin: str | None = None,
) -> ChunkTriageResult:
    """Analyze a short (3-7s) authorized stream chunk and emit a fast triage badge."""
    if not authorized_stream:
        raise ValueError(
            "Live chunk triage is restricted to user-initiated authorized streams only."
        )

    sha256 = compute_sha256(file_path)
    raw = run_ffprobe(file_path, ffprobe_bin=ffprobe_bin, timeout_sec=15)
    media = parse_ffprobe_metadata(raw, include_raw=False)
    provenance = inspect_provenance(file_path, media)
    signals = run_detectors(file_path, media, ffmpeg_bin=ffmpeg_bin)
    verdict = calibrate_verdict(provenance, signals)

    duration = media.duration_sec
    within_window = True
    duration_note = ""
    if duration is not None and (
        duration < RECOMMENDED_MIN_CHUNK_SEC or duration > RECOMMENDED_MAX_CHUNK_SEC
    ):
        within_window = False
        duration_note = (
            f" Chunk duration ({duration:.1f}s) is outside the recommended "
            f"{RECOMMENDED_MIN_CHUNK_SEC:.0f}-{RECOMMENDED_MAX_CHUNK_SEC:.0f}s triage window."
        )

    badge, escalate = _map_verdict_to_badge(
        label=verdict.label,
        band=verdict.band,
        compression_degraded=verdict.calibration.compression_degraded,
    )

    summary = (
        f"[{badge.upper()}] {verdict.rationale}{duration_note} "
        "Triage badge only; run /analyze on the full recording for a post-call evidence dossier."
    )

    return ChunkTriageResult(
        triage_id=uuid.uuid4().hex[:12],
        analyzed_at_utc=datetime.now(timezone.utc),
        stream_id=stream_id,
        chunk_index=chunk_index,
        source_type=source_type,
        authorized_stream=authorized_stream,
        duration_sec=duration,
        within_target_window=within_window,
        sha256=sha256,
        badge=badge,
        fused_fake_probability=verdict.calibration.fused_fake_probability,
        compression_degraded=verdict.calibration.compression_degraded,
        escalation_recommended=escalate,
        summary=summary,
        signals=signals,
    )
