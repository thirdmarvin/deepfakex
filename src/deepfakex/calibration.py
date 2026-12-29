"""Phase 2 calibrated verdict fusion with an explicit inconclusive band."""

from __future__ import annotations

from deepfakex.schemas import (
    CalibrationSummary,
    DetectorSignal,
    ProvenanceSummary,
    VerdictSummary,
)

BASE_SIGNAL_WEIGHTS: dict[str, float] = {
    "video_face": 0.45,
    "audio_spectrogram": 0.30,
    "lip_sync": 0.25,
}

BASE_INCONCLUSIVE_LOWER = 0.35
BASE_INCONCLUSIVE_UPPER = 0.65
MIN_TOTAL_EFFECTIVE_CONFIDENCE = 0.40


def calibrate_verdict(
    provenance: ProvenanceSummary,
    signals: list[DetectorSignal],
) -> VerdictSummary:
    """Fuse provenance and detector signals into a calibrated verdict with explicit inconclusive band."""
    quality_factor = 1.0
    compression_degraded = False

    for sig in signals:
        if sig.name == "compression_quality":
            quality_factor = float(sig.metrics.get("effective_quality_factor", 1.0))
            compression_degraded = bool(sig.metrics.get("compression_degraded", False))
            break

    # Widen the inconclusive band when media is heavily re-compressed (e.g., WhatsApp CRF 32)
    if compression_degraded:
        lower = 0.25
        upper = 0.75
    else:
        lower = BASE_INCONCLUSIVE_LOWER
        upper = BASE_INCONCLUSIVE_UPPER

    weighted_sum = 0.0
    weight_total = 0.0
    weights_used: dict[str, float] = {}
    max_signal_confidence = 0.0

    for sig in signals:
        if sig.name not in BASE_SIGNAL_WEIGHTS:
            continue
        if sig.status != "ok" or sig.fake_probability is None or sig.confidence <= 0.0:
            continue
        eff_weight = BASE_SIGNAL_WEIGHTS[sig.name] * sig.confidence
        weighted_sum += sig.fake_probability * eff_weight
        weight_total += eff_weight
        weights_used[sig.name] = round(eff_weight, 4)
        max_signal_confidence = max(max_signal_confidence, sig.confidence)

    raw_prob = (weighted_sum / weight_total) if weight_total > 0 else None

    # Pull fused probability slightly toward 0.50 when compression degrades evidence quality
    fused_prob: float | None = None
    if raw_prob is not None:
        damped = 0.5 + (raw_prob - 0.5) * quality_factor
        fused_prob = round(max(0.0, min(1.0, damped)), 4)

    calibration = CalibrationSummary(
        fused_fake_probability=fused_prob,
        inconclusive_lower=lower,
        inconclusive_upper=upper,
        effective_quality_factor=round(quality_factor, 4),
        compression_degraded=compression_degraded,
        weights_used=weights_used,
    )

    # 1. Explicit AI generator tag in container metadata is a strong synthetic indicator
    if provenance.ai_generator_hints:
        hints = ", ".join(provenance.ai_generator_hints)
        prob = max(fused_prob or 0.85, 0.85)
        calibration.fused_fake_probability = round(prob, 4)
        return VerdictSummary(
            label="likely_fake",
            confidence=round(prob, 4),
            band="fake_high",
            rationale=(
                f"Container metadata contains explicit AI generator hint(s) ({hints}). "
                "Verify full provenance and media signals in context."
            ),
            calibration=calibration,
        )

    # 2. Validated C2PA Content Credentials with no high-confidence manipulation conflict
    if provenance.status == "verified" and (fused_prob is None or fused_prob < upper):
        real_conf = round(max(0.80, 1.0 - (fused_prob or 0.15)), 4)
        return VerdictSummary(
            label="likely_real",
            confidence=real_conf,
            band="real_high",
            rationale=(
                "Cryptographically verified C2PA Content Credentials present with no "
                "conflicting high-confidence manipulation signal."
            ),
            calibration=calibration,
        )

    # 3. Guardrail: if no high-confidence detector is active (e.g., CPU baseline only),
    #    explicitly stay in the inconclusive band rather than over-claiming.
    if fused_prob is None or max_signal_confidence < MIN_TOTAL_EFFECTIVE_CONFIDENCE:
        extra = (
            " Heavy compression/re-encoding further widens the inconclusive band."
            if compression_degraded
            else ""
        )
        return VerdictSummary(
            label="inconclusive",
            confidence=round(max_signal_confidence * quality_factor, 4),
            band="inconclusive",
            rationale=(
                "Insufficient high-confidence forensic evidence (CPU telemetry baseline active; "
                "no verified C2PA credentials or GPU neural detector verdict). "
                f"Held in explicit inconclusive band [{lower:.2f}, {upper:.2f}].{extra}"
            ),
            calibration=calibration,
        )

    # 4. Calibrated decision bands when GPU / high-confidence detectors are active
    if lower <= fused_prob <= upper:
        return VerdictSummary(
            label="inconclusive",
            confidence=round(abs(fused_prob - 0.5) * 2.0 * quality_factor, 4),
            band="inconclusive",
            rationale=(
                f"Fused fake probability ({fused_prob:.2f}) falls within the calibrated "
                f"inconclusive band [{lower:.2f}, {upper:.2f}]"
                + (" (widened due to compression degradation)." if compression_degraded else ".")
            ),
            calibration=calibration,
        )

    if fused_prob > upper:
        band = "fake_high" if fused_prob >= 0.85 else "fake_moderate"
        return VerdictSummary(
            label="likely_fake",
            confidence=round(fused_prob * quality_factor, 4),
            band=band,
            rationale=(
                f"Fused fake probability ({fused_prob:.2f}) exceeds upper inconclusive "
                f"threshold ({upper:.2f})."
            ),
            calibration=calibration,
        )

    band = "real_high" if fused_prob <= 0.15 else "real_moderate"
    return VerdictSummary(
        label="likely_real",
        confidence=round((1.0 - fused_prob) * quality_factor, 4),
        band=band,
        rationale=(
            f"Fused fake probability ({fused_prob:.2f}) is below lower inconclusive "
            f"threshold ({lower:.2f})."
        ),
        calibration=calibration,
    )
