"""Unit and regression tests for deterministic CPU-only shadow math telemetry."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deepfakex.calibration import calibrate_verdict
from deepfakex.math_forensics import (
    compute_math_forensics,
    conformal_prediction_set,
    dempster_shafer_combine,
    disagreement_metrics,
    fft_high_freq_ratio,
    is_math_telemetry_enabled,
    log_odds_fusion,
)
from deepfakex.schemas import DetectorSignal, ProvenanceSummary


def test_math_forensics_boundary_safety_at_zero_and_one() -> None:
    """All probabilistic formulas must stay finite and well-defined at p=0.0 and p=1.0."""
    for pv, pa in [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)]:
        lo = log_odds_fusion(p_video=pv, p_audio=pa, w_video=0.55, w_audio=0.45, c2pa_missing=True)
        assert math.isfinite(lo["s_logit"])
        assert 0.0 <= lo["p_bayesian"] <= 1.0

        dm = disagreement_metrics(p_audio=pa, p_wav2vec2=pa, p_xlsr=pv, p_video=pv)
        assert dm["audio_entropy"] is not None and math.isfinite(dm["audio_entropy"]) and dm["audio_entropy"] >= 0.0
        assert dm["audio_delta"] is not None and 0.0 <= dm["audio_delta"] <= 1.0
        assert dm["cross_modal_delta"] is not None and 0.0 <= dm["cross_modal_delta"] <= 1.0

        ds = dempster_shafer_combine(p_video=pv, p_audio=pa, r_video=1.0, r_audio=1.0)
        assert math.isfinite(ds["m_fake"]) and math.isfinite(ds["m_real"]) and math.isfinite(ds["m_uncertain"])
        assert 0.0 <= ds["conflict_k"] <= 1.0
        assert math.isclose(ds["m_fake"] + ds["m_real"] + ds["m_uncertain"], 1.0, abs_tol=1e-4)

        cp = conformal_prediction_set(p_fused=pa, q=0.20)
        assert cp["gate_label"] in {"likely_fake", "likely_real", "inconclusive_escalate"}

    # Default q=None returns uncalibrated cleanly
    cp_uncal = conformal_prediction_set(p_fused=0.5, q=None)
    assert cp_uncal == {"q": None, "prediction_set": [], "gate_label": "uncalibrated"}


def test_conformal_prediction_set_labels() -> None:
    assert conformal_prediction_set(0.90, q=0.20)["gate_label"] == "likely_fake"
    assert conformal_prediction_set(0.10, q=0.20)["gate_label"] == "likely_real"
    # Both included -> inconclusive_escalate
    both = conformal_prediction_set(0.50, q=0.60)
    assert both["prediction_set"] == ["fake", "real"]
    assert both["gate_label"] == "inconclusive_escalate"
    # Empty set -> inconclusive_escalate
    empty = conformal_prediction_set(0.50, q=0.20)
    assert empty["prediction_set"] == []
    assert empty["gate_label"] == "inconclusive_escalate"


def test_fft_high_freq_ratio_separates_smooth_vs_high_freq_and_caps_at_8_frames() -> None:
    smooth_crop = np.full((64, 64), 128, dtype=np.float32)
    yy, xx = np.indices((64, 64))
    checker_crop = (((yy + xx) % 2) * 255).astype(np.float32)

    res_smooth = fft_high_freq_ratio([smooth_crop] * 12, max_frames=8)
    res_checker = fft_high_freq_ratio([checker_crop] * 12, max_frames=8)

    assert res_smooth["frames_sampled"] == 8
    assert res_checker["frames_sampled"] == 8
    assert res_smooth["mean_r_hf"] is not None and res_smooth["mean_r_hf"] < 1e-4
    assert res_checker["mean_r_hf"] is not None and res_checker["mean_r_hf"] > 0.45


def test_heygen_case_study_2_shadow_telemetry_preserves_verdict_and_fused_byte_for_byte() -> None:
    """HeyGen Case Study 2 regression:
    p_video=0.0001, p_audio=0.6836, p_wav2vec2=0.9114, p_xlsr=0.0001, c2pa_missing=True.
    Verify all 5 shadow formulas AND confirm existing verdict + fused_fake_probability (0.2861)
    remain byte-for-byte identical.
    """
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
                "clip_probs": [0.0001, 0.0001, 0.0001],
                "alignment_mode": "yunet_clip_locked_5pt",
            },
        ),
        DetectorSignal(
            name="audio_spectrogram",
            status="ok",
            backend="modal_gpu:cuda:wav2vec2_xlsr_ensemble",
            fake_probability=0.6836,
            confidence=0.85,
            metrics={
                "wav2vec2_score": 0.9114,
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
        ),
    ]

    verdict_before = calibrate_verdict(provenance, signals)
    verdict_before_json = verdict_before.model_dump_json()

    # Exact HeyGen Case Study 2 baseline expectations
    assert verdict_before.label == "likely_fake"
    assert verdict_before.band == "fake_moderate"
    assert verdict_before.calibration.escalation_reason == "modality_conflict_strict_no_c2pa_fake"
    assert verdict_before.calibration.inconclusive_upper == 0.55
    assert verdict_before.calibration.fused_fake_probability == 0.2861

    shadow = compute_math_forensics(
        provenance=provenance,
        signals=signals,
        verdict=verdict_before,
        file_path=None,
        media=None,
    )

    # Confirm verdict object was NOT mutated (byte-for-byte identical JSON)
    assert verdict_before.model_dump_json() == verdict_before_json
    assert verdict_before.calibration.fused_fake_probability == 0.2861

    # Confirm shadow metadata & mathematical outputs
    assert shadow["mode"] == "shadow_only"
    assert shadow["note"] == "Does not alter verdict or fused_fake_probability"
    assert shadow["log_odds_fusion"]["s_logit"] < 0.0
    assert 0.0 < shadow["log_odds_fusion"]["p_bayesian"] < 0.1
    assert shadow["disagreement_metrics"]["audio_delta"] == pytest.approx(0.9113, abs=1e-4)
    assert shadow["disagreement_metrics"]["cross_modal_delta"] == pytest.approx(0.9113, abs=1e-4)
    assert shadow["disagreement_metrics"]["audio_entropy"] == pytest.approx(0.6241, abs=1e-3)
    assert shadow["dempster_shafer"]["conflict_k"] > 0.45
    assert math.isclose(
        shadow["dempster_shafer"]["m_fake"]
        + shadow["dempster_shafer"]["m_real"]
        + shadow["dempster_shafer"]["m_uncertain"],
        1.0,
        abs_tol=1e-4,
    )
    assert shadow["conformal_gate"] == {"q": None, "prediction_set": [], "gate_label": "uncalibrated"}
    assert shadow["fft_high_freq_ratio"] == {"frames_sampled": 0, "mean_r_hf": None, "std_r_hf": None}


def test_enable_math_telemetry_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPFAKEX_ENABLE_MATH_TELEMETRY", "1")
    assert is_math_telemetry_enabled() is True
    monkeypatch.setenv("DEEPFAKEX_ENABLE_MATH_TELEMETRY", "0")
    assert is_math_telemetry_enabled() is False
