"""Pydantic schemas for DeepfakeX Phase 1 evidence dossiers."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class StreamSummary(BaseModel):
    index: int
    codec_type: str
    codec_name: str | None = None
    codec_long_name: str | None = None
    profile: str | None = None
    width: int | None = None
    height: int | None = None
    pix_fmt: str | None = None
    fps: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    channel_layout: str | None = None
    bit_rate: int | None = None
    duration_sec: float | None = None
    nb_frames: int | None = None
    tags: dict[str, str] = Field(default_factory=dict)


class ContainerMetadata(BaseModel):
    format_name: str | None = None
    format_long_name: str | None = None
    duration_sec: float | None = None
    size_bytes: int | None = None
    bit_rate: int | None = None
    nb_streams: int = 0
    tags: dict[str, str] = Field(default_factory=dict)
    video_streams: list[StreamSummary] = Field(default_factory=list)
    audio_streams: list[StreamSummary] = Field(default_factory=list)
    other_streams: list[StreamSummary] = Field(default_factory=list)
    raw_ffprobe: dict[str, Any] | None = None


class ProvenanceSummary(BaseModel):
    status: Literal["not_evaluated_phase1", "verified", "missing", "invalid"] = (
        "not_evaluated_phase1"
    )
    c2pa_present: bool | None = None
    notes: str = "C2PA and metadata provenance checks are scheduled for Phase 2."


class VerdictSummary(BaseModel):
    label: Literal["inconclusive", "likely_real", "likely_fake"] = "inconclusive"
    confidence: float | None = None
    band: Literal["inconclusive", "low", "medium", "high"] = "inconclusive"
    rationale: str = (
        "Phase 1 skeleton: cryptographic hash and ffprobe metadata captured; "
        "forensic ML detectors are scheduled for Phase 2."
    )


class AnalysisDossier(BaseModel):
    dossier_id: str
    analyzed_at_utc: datetime
    schema_version: str = "0.1.0"
    phase: int = 1
    mode: Literal["full_file", "live_chunk"] = "full_file"
    filename: str
    content_type: str | None = None
    size_bytes: int
    sha256: str
    media: ContainerMetadata
    provenance: ProvenanceSummary = Field(default_factory=ProvenanceSummary)
    verdict: VerdictSummary = Field(default_factory=VerdictSummary)
    saved_to: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "deepfakex"
    version: str = "0.1.0"
    phase: int = 1
    ffprobe_available: bool
    ffprobe_path: str | None = None
    outputs_dir: str
