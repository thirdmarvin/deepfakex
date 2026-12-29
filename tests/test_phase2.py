"""Unit and integration tests for Phase 2 provenance, detectors, and calibrated inconclusive band."""

from __future__ import annotations

import subprocess
from pathlib import Path

from deepfakex.calibration import calibrate_verdict
from deepfakex.forensics import analyze_media_file
from deepfakex.schemas import DetectorSignal, ProvenanceSummary


def _make_clip_with_metadata(target: Path, metadata_comment: str, crf: int = 23) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=2:size=640x360:rate=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-metadata",
        f"comment={metadata_comment}",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def test_ai_generator_metadata_hint_triggers_likely_fake(tmp_path: Path) -> None:
    clip = _make_clip_with_metadata(tmp_path / "ai_tagged.mp4", "Generated with Runway Gen-3")
    dossier = analyze_media_file(clip)

    assert "runway" in dossier.provenance.ai_generator_hints
    assert "ai_generator_tag_detected" in dossier.provenance.metadata_flags
    assert dossier.verdict.label == "likely_fake"
    assert dossier.verdict.band == "fake_high"


def test_calibrated_verdict_widens_inconclusive_band_under_heavy_compression() -> None:
    provenance = ProvenanceSummary(status="stripped_or_reencoded", c2pa_present=False)
    signals = [
        DetectorSignal(
            name="compression_quality",
            status="degraded",
            backend="ffprobe_compression_analyzer",
            confidence=1.0,
            metrics={
                "effective_quality_factor": 0.45,
                "compression_degraded": True,
            },
        ),
        DetectorSignal(
            name="video_face",
            status="ok",
            backend="pytorch_gpu:test",
            fake_probability=0.72,
            confidence=0.85,
        ),
        DetectorSignal(
            name="audio_spectrogram",
            status="ok",
            backend="pytorch_gpu:test",
            fake_probability=0.68,
            confidence=0.80,
        ),
    ]

    verdict = calibrate_verdict(provenance, signals)
    assert verdict.calibration.compression_degraded is True
    assert verdict.calibration.inconclusive_lower == 0.25
    assert verdict.calibration.inconclusive_upper == 0.75
    assert verdict.label == "inconclusive"
    assert verdict.band == "inconclusive"


def test_calibrated_verdict_high_confidence_gpu_fake_and_real() -> None:
    provenance = ProvenanceSummary(status="missing", c2pa_present=False)
    clean_quality = DetectorSignal(
        name="compression_quality",
        status="ok",
        backend="ffprobe_compression_analyzer",
        confidence=1.0,
        metrics={"effective_quality_factor": 1.0, "compression_degraded": False},
    )

    fake_verdict = calibrate_verdict(
        provenance,
        [
            clean_quality,
            DetectorSignal(
                name="video_face",
                status="ok",
                backend="pytorch_gpu:test",
                fake_probability=0.92,
                confidence=0.90,
            ),
            DetectorSignal(
                name="audio_spectrogram",
                status="ok",
                backend="pytorch_gpu:test",
                fake_probability=0.88,
                confidence=0.85,
            ),
        ],
    )
    assert fake_verdict.label == "likely_fake"
    assert fake_verdict.band == "fake_high"

    real_verdict = calibrate_verdict(
        provenance,
        [
            clean_quality,
            DetectorSignal(
                name="video_face",
                status="ok",
                backend="pytorch_gpu:test",
                fake_probability=0.08,
                confidence=0.90,
            ),
            DetectorSignal(
                name="audio_spectrogram",
                status="ok",
                backend="pytorch_gpu:test",
                fake_probability=0.12,
                confidence=0.85,
            ),
        ],
    )
    assert real_verdict.label == "likely_real"
    assert real_verdict.band == "real_high"


def test_verified_c2pa_provenance_yields_likely_real() -> None:
    provenance = ProvenanceSummary(
        status="verified",
        c2pa_present=True,
        c2pa_sdk_available=True,
        claim_generator="CameraApp/1.0",
        signer="Trusted Camera CA",
    )
    verdict = calibrate_verdict(provenance, [])
    assert verdict.label == "likely_real"
    assert verdict.band == "real_high"
