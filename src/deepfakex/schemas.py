"""Pydantic schemas for DeepfakeX Phase 2 evidence dossiers, provenance, and calibration."""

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
    status: Literal[
        "verified",
        "signed_untrusted",
        "invalid",
        "missing",
        "stripped_or_reencoded",
    ] = "missing"
    c2pa_present: bool = False
    c2pa_sdk_available: bool = False
    claim_generator: str | None = None
    signer: str | None = None
    assertions: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    encoder_software: str | None = None
    ai_generator_hints: list[str] = Field(default_factory=list)
    c2pa_ai_generator: str | None = None
    metadata_flags: list[str] = Field(default_factory=list)
    notes: str = ""


class DetectorSignal(BaseModel):
    name: Literal[
        "video_face",
        "audio_spectrogram",
        "lip_sync",
        "compression_quality",
    ]
    status: Literal["ok", "not_applicable", "unavailable", "degraded"]
    backend: str
    fake_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    metrics: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class CalibrationSummary(BaseModel):
    fused_fake_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    inconclusive_lower: float = 0.35
    inconclusive_upper: float = 0.55
    effective_quality_factor: float = Field(default=1.0, ge=0.0, le=1.0)
    compression_degraded: bool = False
    weights_used: dict[str, float] = Field(default_factory=dict)
    calibration_status: str = "CALIBRATION_LOCKED_PHASE4_SDFVD_055"
    quality_floor_code: str | None = None
    modality_conflict: bool = False
    escalation_reason: str | None = None


class VerdictSummary(BaseModel):
    label: Literal["inconclusive", "likely_real", "likely_fake"] = "inconclusive"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    band: Literal[
        "real_high",
        "real_moderate",
        "inconclusive",
        "fake_moderate",
        "fake_high",
    ] = "inconclusive"
    rationale: str = ""
    calibration: CalibrationSummary = Field(default_factory=CalibrationSummary)


class AnalysisDossier(BaseModel):
    dossier_id: str
    analyzed_at_utc: datetime
    schema_version: str = "0.2.0"
    phase: int = 2
    mode: Literal["full_file", "live_chunk"] = "full_file"
    git_commit: str | None = None
    filename: str
    content_type: str | None = None
    size_bytes: int
    sha256: str
    media: ContainerMetadata
    provenance: ProvenanceSummary = Field(default_factory=ProvenanceSummary)
    signals: list[DetectorSignal] = Field(default_factory=list)
    verdict: VerdictSummary = Field(default_factory=VerdictSummary)
    shadow_signals: dict[str, Any] = Field(default_factory=dict)
    saved_to: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "deepfakex"
    version: str = "0.2.0"
    phase: int = 2
    git_commit: str | None = None
    ffprobe_available: bool
    ffprobe_path: str | None = None
    c2pa_available: bool = False
    gpu_backend_configured: bool = False
    outputs_dir: str
