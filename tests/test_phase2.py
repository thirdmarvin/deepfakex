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


def test_whatsapp_real_clip_audio_only_false_positive_regression() -> None:
    """Regression test for real WhatsApp clip (baseline b7b070c60cb2_d5a675456a4c.json).

    Ground truth: REAL live-recorded video shared over WhatsApp.
    Previously emitted likely_fake (fake_high, 0.8529) due to AASIST over-scoring
    lossy AAC audio while video_face and lip_sync were not_applicable.
    Must now be held in explicit inconclusive band.
    """
    provenance = ProvenanceSummary(status="stripped_or_reencoded", c2pa_present=False)
    signals = [
        DetectorSignal(
            name="compression_quality",
            status="ok",
            backend="ffprobe_compression_analyzer",
            confidence=1.0,
            metrics={
                "effective_quality_factor": 0.90,
                "compression_degraded": False,
                "video_stream_count": 1,
                "audio_stream_count": 1,
                "audio_codec": "aac",
                "audio_bit_rate": 96000,
                "lossy_audio": True,
                "social_compressed_audio": True,
            },
        ),
        DetectorSignal(
            name="video_face",
            status="not_applicable",
            backend="modal_gpu:cuda:ftcn_tt",
            fake_probability=None,
            confidence=0.0,
            notes="No face detected in sampled frames.",
        ),
        DetectorSignal(
            name="audio_spectrogram",
            status="ok",
            backend="modal_gpu:cuda:aasist",
            fake_probability=0.8529,
            confidence=0.80,
        ),
        DetectorSignal(
            name="lip_sync",
            status="not_applicable",
            backend="cpu_forensic_baseline",
            fake_probability=None,
            confidence=0.0,
        ),
    ]

    verdict = calibrate_verdict(provenance, signals)
    assert verdict.label == "inconclusive"
    assert verdict.band == "inconclusive"
    assert verdict.calibration.inconclusive_lower == 0.25
    assert verdict.calibration.inconclusive_upper == 0.75
    assert verdict.calibration.fused_fake_probability is not None
    assert verdict.calibration.fused_fake_probability < 0.75
    assert "Single-modality audio signal only" in verdict.rationale


def test_single_modality_cannot_emit_fake_high_without_corroboration() -> None:
    """Even on clean uncompressed media, a single uncorroborated modality is capped at fake_moderate."""
    provenance = ProvenanceSummary(status="missing", c2pa_present=False)
    signals = [
        DetectorSignal(
            name="compression_quality",
            status="ok",
            backend="ffprobe_compression_analyzer",
            confidence=1.0,
            metrics={"effective_quality_factor": 1.0, "compression_degraded": False},
        ),
        DetectorSignal(
            name="video_face",
            status="ok",
            backend="modal_gpu:cuda:ftcn_tt",
            fake_probability=0.95,
            confidence=0.85,
        ),
    ]

    verdict = calibrate_verdict(provenance, signals)
    assert verdict.label == "likely_fake"
    assert verdict.band == "fake_moderate"


def test_audio_spike_with_inconclusive_face_and_neutral_lipsync_returns_inconclusive() -> None:
    """Regression test for real camera-roll clip (VID_20261229_220832.mp4).

    Audio high (0.93) + Face inconclusive (0.50) + Lip-sync neutral baseline (0.50)
    must return inconclusive ('Unclear / Needs Review'), NOT likely_fake.
    """
    provenance = ProvenanceSummary(status="missing", c2pa_present=False)
    signals = [
        DetectorSignal(
            name="compression_quality",
            status="ok",
            backend="ffprobe_compression_analyzer",
            confidence=1.0,
            metrics={"effective_quality_factor": 1.0, "compression_degraded": False},
        ),
        DetectorSignal(
            name="video_face",
            status="ok",
            backend="modal_gpu:cuda:ftcn_tt",
            fake_probability=0.50,
            confidence=0.85,
        ),
        DetectorSignal(
            name="audio_spectrogram",
            status="ok",
            backend="modal_gpu:cuda:aasist",
            fake_probability=0.93,
            confidence=0.80,
        ),
        DetectorSignal(
            name="lip_sync",
            status="ok",
            backend="cpu_forensic_baseline",
            fake_probability=0.50,
            confidence=0.15,
        ),
    ]

    verdict = calibrate_verdict(provenance, signals)
    assert verdict.label == "inconclusive"
    assert verdict.band == "inconclusive"
    assert "Single-signal spike" in verdict.rationale
    assert "audio_spectrogram=0.93" in verdict.rationale
    assert "video_face=0.50" in verdict.rationale


def test_degraded_face_detection_triggers_inconclusive_quality_floor() -> None:
    """When face detection or alignment degrades, emit INCONCLUSIVE_QUALITY_FLOOR instead of a hard verdict."""
    provenance = ProvenanceSummary(status="missing", c2pa_present=False)
    signals = [
        DetectorSignal(
            name="compression_quality",
            status="ok",
            backend="ffprobe_compression_analyzer",
            confidence=1.0,
            metrics={"effective_quality_factor": 1.0, "compression_degraded": False},
        ),
        DetectorSignal(
            name="video_face",
            status="ok",
            backend="modal_gpu:cuda:ftcn_tt",
            fake_probability=0.92,
            confidence=0.85,
            metrics={
                "sampled_frames": 64,
                "faces_detected": 4,
                "face_detection_rate": 0.0625,
                "alignment_mode": "haar_clip_locked_box",
            },
        ),
    ]

    verdict = calibrate_verdict(provenance, signals)
    assert verdict.label == "inconclusive"
    assert verdict.band == "inconclusive"
    assert verdict.calibration.quality_floor_code == "INCONCLUSIVE_QUALITY_FLOOR"
    assert verdict.calibration.calibration_status == "CALIBRATION_LOCKED_PHASE4_SDFVD_055"
    assert "INCONCLUSIVE_QUALITY_FLOOR" in verdict.rationale


def test_silent_video_excludes_audio_from_fused_and_uses_055_cutoff() -> None:
    """Silent FF++ videos must not let missing/None audio or neutral lip_sync pull fused below 0.55."""
    provenance = ProvenanceSummary(status="missing", c2pa_present=False)
    signals = [
        DetectorSignal(
            name="compression_quality",
            status="ok",
            backend="ffprobe_compression_analyzer",
            confidence=1.0,
            metrics={
                "effective_quality_factor": 1.0,
                "compression_degraded": False,
                "video_stream_count": 1,
                "audio_stream_count": 0,
            },
        ),
        DetectorSignal(
            name="video_face",
            status="ok",
            backend="modal_gpu:cuda:ftcn_tt",
            fake_probability=0.60,
            confidence=0.85,
            metrics={"sampled_frames": 96, "faces_detected": 96, "alignment_mode": "yunet_clip_locked_5pt"},
        ),
        DetectorSignal(
            name="audio_spectrogram",
            status="not_applicable",
            backend="modal_gpu:cuda:wav2vec2_xlsr_ensemble",
            fake_probability=None,
            confidence=0.0,
        ),
        DetectorSignal(
            name="lip_sync",
            status="ok",
            backend="cpu_forensic_baseline",
            fake_probability=0.50,
            confidence=0.15,
        ),
    ]

    verdict = calibrate_verdict(provenance, signals)
    assert "audio_spectrogram" not in verdict.calibration.weights_used
    assert "lip_sync" not in verdict.calibration.weights_used
    assert verdict.calibration.inconclusive_upper == 0.55
    assert verdict.calibration.fused_fake_probability == 0.60
    assert verdict.label == "likely_fake"


def test_heygen_fake_mp4_regression_modality_conflict_and_c2pa_provenance() -> None:
    """Regression test for HeyGen AI avatar + voice clip (`fake.mp4`, deepfakex_forensic_report_869578d96904.json).

    Exact signals:
    - video_face (modal_gpu:cuda:ftcn_tt): 0.0001 (windows: 0.0001, 0.0001, 0.0002)
    - audio_spectrogram (modal_gpu:cuda:wav2vec2_xlsr_ensemble): 0.6718 (wav2vec2=0.8957, xlsr=0.0001)
    - lip_sync (cpu_forensic_baseline): 0.50 (confidence=0.15)
    - provenance (C2PA): c2pa_present=True, status='signed_untrusted', claim_generator='HeyGen',
      signer='HeyGen Technology Inc.'
    """
    signals = [
        DetectorSignal(
            name="compression_quality",
            status="ok",
            backend="ffprobe_compression_analyzer",
            confidence=1.0,
            metrics={
                "effective_quality_factor": 1.0,
                "compression_degraded": False,
                "video_stream_count": 1,
                "audio_stream_count": 1,
                "audio_codec": "aac",
            },
        ),
        DetectorSignal(
            name="video_face",
            status="ok",
            backend="modal_gpu:cuda:ftcn_tt",
            fake_probability=0.0001,
            confidence=0.85,
            metrics={
                "sampled_frames": 128,
                "faces_detected": 128,
                "clip_probs": [0.0001, 0.0001, 0.0002],
                "alignment_mode": "yunet_clip_locked_5pt",
            },
        ),
        DetectorSignal(
            name="audio_spectrogram",
            status="ok",
            backend="modal_gpu:cuda:wav2vec2_xlsr_ensemble",
            fake_probability=0.6718,
            confidence=0.85,
            metrics={
                "wav2vec2_score": 0.8957,
                "xlsr_sls_score": 0.0001,
                "primary_weight": 0.75,
            },
        ),
        DetectorSignal(
            name="lip_sync",
            status="ok",
            backend="cpu_forensic_baseline",
            fake_probability=0.50,
            confidence=0.15,
            metrics={"av_energy_correlation": 0.0237},
        ),
    ]

    # 1. With HeyGen C2PA provenance: MUST escalate to likely_fake (NOT likely_real)
    #    while preserving the raw ML fused score transparently.
    heygen_prov = ProvenanceSummary(
        status="signed_untrusted",
        c2pa_present=True,
        c2pa_sdk_available=True,
        claim_generator="HeyGen",
        signer="HeyGen Technology Inc.",
        c2pa_ai_generator="heygen",
        metadata_flags=[
            "camera_and_timestamp_metadata_absent",
            "reencoded_by_transcoder",
            "c2pa_ai_generator_detected",
        ],
    )
    verdict_c2pa = calibrate_verdict(heygen_prov, signals)
    assert verdict_c2pa.label == "likely_fake"
    assert verdict_c2pa.band == "fake_moderate"
    assert verdict_c2pa.calibration.inconclusive_upper == 0.55
    assert verdict_c2pa.calibration.modality_conflict is True
    assert verdict_c2pa.calibration.escalation_reason == "modality_conflict_with_c2pa_ai_provenance"
    # Raw ML fused score (~0.2816) is NOT overwritten/conflated with provenance
    assert verdict_c2pa.calibration.fused_fake_probability is not None
    assert verdict_c2pa.calibration.fused_fake_probability < 0.35
    assert "HeyGen" in verdict_c2pa.rationale
    assert "0.8957" in verdict_c2pa.rationale

    # 2. Same ML signals WITHOUT C2PA: MUST escalate out of likely_real to inconclusive (suspicious_audio)
    no_c2pa_prov = ProvenanceSummary(status="missing", c2pa_present=False)
    verdict_no_c2pa = calibrate_verdict(no_c2pa_prov, signals)
    assert verdict_no_c2pa.label == "inconclusive"
    assert verdict_no_c2pa.band == "inconclusive"
    assert verdict_no_c2pa.calibration.modality_conflict is True
    assert verdict_no_c2pa.calibration.escalation_reason == "modality_conflict_suspicious_audio"
    assert "MODALITY_CONFLICT" in verdict_no_c2pa.rationale


def test_strict_no_c2pa_modality_conflict_escalation_and_guards() -> None:
    """Strict no-C2PA rule escalates to likely_fake (fake_moderate) ONLY when ALL guards hold:
    - audio_spectrogram >= 0.75 OR wav2vec2_score >= 0.90
    - video_face < 0.05 across all evaluated clip windows AND faces_detected > 0
    - has_audio_stream is true (not silent_video) and audio signal status == 'ok'
    Raw ML fused_fake_probability must remain untouched.
    """
    no_c2pa = ProvenanceSummary(status="missing", c2pa_present=False)

    def _make_signals(
        *,
        audio_prob: float = 0.78,
        w2v_score: float = 0.92,
        video_prob: float = 0.002,
        clip_probs: list[float] | None = None,
        faces_detected: int = 96,
        audio_stream_count: int = 1,
    ) -> list[DetectorSignal]:
        return [
            DetectorSignal(
                name="compression_quality",
                status="ok",
                backend="ffprobe_compression_analyzer",
                confidence=1.0,
                metrics={
                    "effective_quality_factor": 1.0,
                    "compression_degraded": False,
                    "video_stream_count": 1,
                    "audio_stream_count": audio_stream_count,
                    "audio_codec": "aac" if audio_stream_count > 0 else None,
                },
            ),
            DetectorSignal(
                name="video_face",
                status="ok",
                backend="modal_gpu:cuda:ftcn_tt",
                fake_probability=video_prob,
                confidence=0.85,
                metrics={
                    "sampled_frames": 96,
                    "faces_detected": faces_detected,
                    "clip_probs": clip_probs if clip_probs is not None else [0.001, 0.002, 0.003],
                    "alignment_mode": "yunet_clip_locked_5pt",
                },
            ),
            DetectorSignal(
                name="audio_spectrogram",
                status="ok",
                backend="modal_gpu:cuda:wav2vec2_xlsr_ensemble",
                fake_probability=audio_prob,
                confidence=0.85,
                metrics={"wav2vec2_score": w2v_score, "xlsr_sls_score": 0.36, "primary_weight": 0.75},
            ),
            DetectorSignal(
                name="lip_sync",
                status="ok",
                backend="cpu_forensic_baseline",
                fake_probability=0.50,
                confidence=0.15,
            ),
        ]

    # 1. All strict criteria met via wav2vec2 >= 0.90 (even with audio_prob=0.69 < 0.75)
    v_strict_w2v = calibrate_verdict(no_c2pa, _make_signals(audio_prob=0.69, w2v_score=0.91))
    assert v_strict_w2v.label == "likely_fake"
    assert v_strict_w2v.band == "fake_moderate"
    assert v_strict_w2v.calibration.modality_conflict is True
    assert v_strict_w2v.calibration.escalation_reason == "modality_conflict_strict_no_c2pa_fake"
    assert v_strict_w2v.calibration.inconclusive_upper == 0.55
    assert v_strict_w2v.calibration.fused_fake_probability is not None
    assert v_strict_w2v.calibration.fused_fake_probability < 0.35

    # 2. All strict criteria met via audio_spectrogram >= 0.75 (with w2v_score=0.88 < 0.90)
    v_strict_ens = calibrate_verdict(no_c2pa, _make_signals(audio_prob=0.76, w2v_score=0.88))
    assert v_strict_ens.label == "likely_fake"
    assert v_strict_ens.band == "fake_moderate"
    assert v_strict_ens.calibration.escalation_reason == "modality_conflict_strict_no_c2pa_fake"

    # 3. Guardrail: one clip window >= 0.05 -> must stay inconclusive (modality_conflict_suspicious_audio)
    v_window_fail = calibrate_verdict(
        no_c2pa,
        _make_signals(audio_prob=0.80, w2v_score=0.95, video_prob=0.02, clip_probs=[0.001, 0.06, 0.001]),
    )
    assert v_window_fail.label == "inconclusive"
    assert v_window_fail.calibration.escalation_reason == "modality_conflict_suspicious_audio"

    # 4. Guardrail: faces_detected == 0 -> must NOT escalate to likely_fake
    v_no_faces = calibrate_verdict(
        no_c2pa,
        _make_signals(audio_prob=0.80, w2v_score=0.95, video_prob=0.001, faces_detected=0),
    )
    assert v_no_faces.label == "inconclusive"
    assert v_no_faces.calibration.escalation_reason != "modality_conflict_strict_no_c2pa_fake"

    # 5. Guardrail: silent video (audio_stream_count == 0) -> must NOT fire strict no-C2PA audio escalation
    v_silent = calibrate_verdict(
        no_c2pa,
        _make_signals(audio_prob=0.85, w2v_score=0.95, video_prob=0.001, audio_stream_count=0),
    )
    assert v_silent.label == "likely_real"
    assert v_silent.calibration.escalation_reason is None



