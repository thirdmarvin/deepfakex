"""Phase 2 calibrated verdict fusion with explicit inconclusive band and single-modality safeguards."""

from __future__ import annotations

from deepfakex.provenance import detect_c2pa_ai_generator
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
BASE_INCONCLUSIVE_UPPER = 0.55
MIN_TOTAL_EFFECTIVE_CONFIDENCE = 0.40
LOSSY_AUDIO_ONLY_DAMPING = 0.55


def calibrate_verdict(
    provenance: ProvenanceSummary,
    signals: list[DetectorSignal],
) -> VerdictSummary:
    """Fuse provenance and detector signals into a calibrated verdict with explicit inconclusive band."""
    quality_factor = 1.0
    compression_degraded = False
    lossy_audio = False
    social_compressed_audio = False
    has_video_stream = False
    audio_stream_count: int | None = None

    for sig in signals:
        if sig.name == "compression_quality":
            quality_factor = float(sig.metrics.get("effective_quality_factor", 1.0))
            compression_degraded = bool(sig.metrics.get("compression_degraded", False))
            lossy_audio = bool(sig.metrics.get("lossy_audio", False))
            social_compressed_audio = bool(sig.metrics.get("social_compressed_audio", False))
            has_video_stream = int(sig.metrics.get("video_stream_count", 0)) > 0
            if "audio_stream_count" in sig.metrics and sig.metrics["audio_stream_count"] is not None:
                audio_stream_count = int(sig.metrics["audio_stream_count"])
            break

    silent_video = audio_stream_count == 0
    audio_sig = next((s for s in signals if s.name == "audio_spectrogram"), None)
    audio_missing = (
        silent_video
        or audio_sig is None
        or audio_sig.status != "ok"
        or audio_sig.fake_probability is None
    )

    reencoded_or_stripped = provenance.status == "stripped_or_reencoded"
    video_face_missing_on_video = any(
        sig.name == "video_face" and sig.status in {"not_applicable", "unavailable"}
        for sig in signals
    )

    weighted_sum = 0.0
    weight_total = 0.0
    weights_used: dict[str, float] = {}
    max_signal_confidence = 0.0
    high_conf_signals: list[DetectorSignal] = []

    for sig in signals:
        if sig.name not in BASE_SIGNAL_WEIGHTS:
            continue
        if sig.name == "audio_spectrogram" and audio_missing:
            continue
        if sig.name == "lip_sync" and silent_video:
            continue
        if sig.status != "ok" or sig.fake_probability is None or sig.confidence <= 0.0:
            continue
        eff_weight = BASE_SIGNAL_WEIGHTS[sig.name] * sig.confidence
        weighted_sum += sig.fake_probability * eff_weight
        weight_total += eff_weight
        weights_used[sig.name] = round(eff_weight, 4)
        max_signal_confidence = max(max_signal_confidence, sig.confidence)
        if sig.confidence >= MIN_TOTAL_EFFECTIVE_CONFIDENCE:
            high_conf_signals.append(sig)

    high_conf_modalities = [s.name for s in high_conf_signals]
    single_modality = len(high_conf_modalities) == 1
    audio_only_uncorroborated = single_modality and high_conf_modalities == ["audio_spectrogram"]
    audio_compression_risk = (
        compression_degraded
        or social_compressed_audio
        or lossy_audio
        or reencoded_or_stripped
        or has_video_stream
        or video_face_missing_on_video
    )

    # Widen the inconclusive band when media is heavily compressed OR when only uncorroborated
    # audio is available on a video / lossy social-media clip (prevents AASIST false positives).
    if compression_degraded or (audio_only_uncorroborated and audio_compression_risk):
        lower = 0.25
        upper = 0.75
    else:
        lower = BASE_INCONCLUSIVE_LOWER
        upper = BASE_INCONCLUSIVE_UPPER

    raw_prob = (weighted_sum / weight_total) if weight_total > 0 else None

    # Pull fused probability toward 0.50 when compression or uncorroborated lossy audio degrades reliability
    effective_damping = quality_factor
    if audio_only_uncorroborated and audio_compression_risk:
        effective_damping = min(effective_damping, LOSSY_AUDIO_ONLY_DAMPING)

    fused_prob: float | None = None
    if raw_prob is not None:
        damped = 0.5 + (raw_prob - 0.5) * effective_damping
        fused_prob = round(max(0.0, min(1.0, damped)), 4)

    calibration = CalibrationSummary(
        fused_fake_probability=fused_prob,
        inconclusive_lower=lower,
        inconclusive_upper=upper,
        effective_quality_factor=round(effective_damping, 4),
        compression_degraded=compression_degraded or (audio_only_uncorroborated and social_compressed_audio),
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

    c2pa_ai_gen = provenance.c2pa_ai_generator or (
        detect_c2pa_ai_generator(provenance.claim_generator, provenance.signer)
        if provenance.c2pa_present
        else None
    )

    # 2. Validated C2PA Content Credentials (non-AI-generator) with no high-confidence manipulation conflict
    if provenance.status == "verified" and not c2pa_ai_gen and (fused_prob is None or fused_prob < upper):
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
            confidence=round(max_signal_confidence * effective_damping, 4),
            band="inconclusive",
            rationale=(
                "Insufficient high-confidence forensic evidence (CPU telemetry baseline active; "
                "no verified C2PA credentials or GPU neural detector verdict). "
                f"Held in explicit inconclusive band [{lower:.2f}, {upper:.2f}].{extra}"
            ),
            calibration=calibration,
        )

    # 4. Face detection / alignment quality floor: surface INCONCLUSIVE_QUALITY_FLOOR
    #    whenever face tracking or alignment degrades instead of forcing a hard verdict.
    vf_sig = next((s for s in signals if s.name == "video_face"), None)
    quality_floor_reason: str | None = None
    if vf_sig is not None:
        vfm = vf_sig.metrics or {}
        if vf_sig.status == "degraded":
            quality_floor_reason = "video_face status is degraded"
        elif vfm.get("load_error"):
            quality_floor_reason = "video_face model load fallback occurred"
        elif vf_sig.status == "ok":
            align_mode = str(vfm.get("alignment_mode") or "").strip().lower()
            sampled = vfm.get("sampled_frames")
            faces = vfm.get("faces_detected")
            det_rate = vfm.get("face_detection_rate")
            if det_rate is None and isinstance(sampled, (int, float)) and sampled > 0 and isinstance(faces, (int, float)):
                det_rate = float(faces) / float(sampled)
            if align_mode == "none":
                quality_floor_reason = "face alignment degraded (alignment_mode=none)"
            elif (
                isinstance(sampled, (int, float))
                and sampled >= 16
                and (
                    (isinstance(det_rate, (int, float)) and float(det_rate) < 0.25)
                    or (isinstance(faces, (int, float)) and int(faces) < 8)
                )
            ):
                quality_floor_reason = f"sparse face detection ({faces}/{sampled} frames)"

    if quality_floor_reason is not None:
        calibration.quality_floor_code = "INCONCLUSIVE_QUALITY_FLOOR"
        return VerdictSummary(
            label="inconclusive",
            confidence=round(abs(fused_prob - 0.5) * 2.0 * effective_damping, 4),
            band="inconclusive",
            rationale=(
                f"INCONCLUSIVE_QUALITY_FLOOR: face detection/alignment degraded ({quality_floor_reason}). "
                f"Held in inconclusive band [{lower:.2f}, {upper:.2f}] instead of forcing a hard verdict."
            ),
            calibration=calibration,
        )

    # 5. Single-modality audio-only guardrail on video / lossy social-media clips:
    #    AASIST frequently over-scores lossy WhatsApp/social AAC audio; never emit likely_fake
    #    from uncorroborated audio alone when visual/lip-sync corroboration is absent.
    if audio_only_uncorroborated and audio_compression_risk:
        return VerdictSummary(
            label="inconclusive",
            confidence=round(abs(fused_prob - 0.5) * 2.0 * effective_damping, 4),
            band="inconclusive",
            rationale=(
                f"Single-modality audio signal only (raw={raw_prob:.2f}, damped={fused_prob:.2f}) "
                "without visual/face or lip-sync corroboration on compressed/lossy media. "
                f"Held in explicit inconclusive band [{lower:.2f}, {upper:.2f}] to prevent "
                "social-codec audio false positives."
            ),
            calibration=calibration,
        )

    # 6. Multi-modal corroboration guardrail: if multiple high-confidence GPU signals ran,
    #    do NOT let a single-signal spike (e.g. audio=0.93) push a clip to likely_fake when
    #    its counterpart (e.g. video_face=0.50) is inconclusive or real.
    flagging_fake = [
        s for s in high_conf_signals if s.fake_probability is not None and s.fake_probability > upper
    ]
    non_flagging = [
        s for s in high_conf_signals if s.fake_probability is not None and s.fake_probability <= upper
    ]
    if fused_prob > upper and len(flagging_fake) == 1 and len(non_flagging) >= 1:
        spiked = flagging_fake[0]
        counterparts = ", ".join(
            f"{s.name}={s.fake_probability:.2f}" for s in non_flagging if s.fake_probability is not None
        )
        return VerdictSummary(
            label="inconclusive",
            confidence=round(abs(fused_prob - 0.5) * 2.0 * effective_damping, 4),
            band="inconclusive",
            rationale=(
                f"Single-signal spike ({spiked.name}={spiked.fake_probability:.2f}) without "
                f"multi-modal corroboration ({counterparts} remained inconclusive/real). "
                "Held as Unclear / Needs Review to prevent single-modality false positives."
            ),
            calibration=calibration,
        )

    # 6b. Modality disagreement / high-confidence single-stream escalation:
    #     Never let a near-zero video_face score (e.g. 0.0001 on studio AI avatars like HeyGen)
    #     average down a strong audio_spectrogram hit (>= 0.65 ensemble or wav2vec2_score >= 0.85)
    #     into likely_real. Keep raw ML fused_fake_probability untouched for transparency.
    video_high_conf = next(
        (s for s in high_conf_signals if s.name == "video_face" and s.fake_probability is not None),
        None,
    )
    audio_high_conf = next(
        (s for s in high_conf_signals if s.name == "audio_spectrogram" and s.fake_probability is not None),
        None,
    )
    if video_high_conf is not None and audio_high_conf is not None:
        v_prob = float(video_high_conf.fake_probability)
        a_prob = float(audio_high_conf.fake_probability)
        a_metrics = audio_high_conf.metrics or {}
        w2v_raw = a_metrics.get("wav2vec2_score", a_metrics.get("primary_prob"))
        w2v_score = float(w2v_raw) if isinstance(w2v_raw, (int, float)) else None
        strong_audio_hit = a_prob >= 0.65 or (w2v_score is not None and w2v_score >= 0.85)
        strong_video_hit = v_prob >= 0.65

        if strong_audio_hit and v_prob < lower:
            calibration.modality_conflict = True
            w2v_note = f", wav2vec2={w2v_score:.4f}" if w2v_score is not None else ""
            noisy_or = round(1.0 - (1.0 - v_prob) * (1.0 - a_prob), 4)
            if c2pa_ai_gen:
                calibration.escalation_reason = "modality_conflict_with_c2pa_ai_provenance"
                gen_label = provenance.claim_generator or c2pa_ai_gen
                signer_note = f" (signer: {provenance.signer})" if provenance.signer else ""
                esc_conf = round(max(a_prob, (w2v_score or 0.0) * 0.90) * effective_damping, 4)
                return VerdictSummary(
                    label="likely_fake",
                    confidence=min(1.0, esc_conf),
                    band="fake_moderate",
                    rationale=(
                        f"MODALITY_CONFLICT + C2PA_AI_PROVENANCE: Strong audio detection "
                        f"(audio_spectrogram={a_prob:.4f}{w2v_note}; noisy-OR={noisy_or:.4f}) "
                        f"corroborated by independent C2PA AI-generator provenance "
                        f"('{gen_label}'{signer_note}, status={provenance.status}). "
                        f"Low video_face ({v_prob:.4f}) and linear fusion ({fused_prob:.4f}) "
                        "did not override to likely_real."
                    ),
                    calibration=calibration,
                )

            # Strict no-C2PA escalation: escalate to likely_fake (fake_moderate) even without C2PA
            # ONLY when ALL hold:
            #  - audio_spectrogram >= 0.75 or wav2vec2_score >= 0.90
            #  - video_face < 0.05 across all evaluated clip windows AND faces_detected > 0
            #  - has_audio_stream is true (not silent_video) and audio signal status == "ok"
            v_metrics = video_high_conf.metrics or {}
            faces_detected_raw = v_metrics.get("faces_detected")
            has_valid_faces = (
                video_high_conf.status == "ok"
                and isinstance(faces_detected_raw, (int, float))
                and faces_detected_raw > 0
            )
            window_probs: list[float] = []
            raw_windows = v_metrics.get("clip_windows")
            if isinstance(raw_windows, list):
                for w in raw_windows:
                    if isinstance(w, dict) and isinstance(w.get("fake_probability"), (int, float)):
                        window_probs.append(float(w["fake_probability"]))
            if not window_probs and isinstance(v_metrics.get("clip_probs"), list):
                for p in v_metrics["clip_probs"]:
                    if isinstance(p, (int, float)):
                        window_probs.append(float(p))
            all_windows_near_zero = v_prob < 0.05 and all(p < 0.05 for p in window_probs)
            strict_audio_hit = a_prob >= 0.75 or (w2v_score is not None and w2v_score >= 0.90)
            has_audio_stream = (not silent_video) and (audio_high_conf.status == "ok")

            if strict_audio_hit and all_windows_near_zero and has_valid_faces and has_audio_stream:
                calibration.escalation_reason = "modality_conflict_strict_no_c2pa_fake"
                esc_conf = round(max(a_prob, (w2v_score or 0.0) * 0.90) * effective_damping, 4)
                return VerdictSummary(
                    label="likely_fake",
                    confidence=min(1.0, esc_conf),
                    band="fake_moderate",
                    rationale=(
                        f"MODALITY_CONFLICT (strict_no_c2pa_fake): High-confidence synthetic audio "
                        f"(audio_spectrogram={a_prob:.4f}{w2v_note}; noisy-OR={noisy_or:.4f}) "
                        f"with near-zero video_face ({v_prob:.4f} < 0.05 across evaluated windows, "
                        f"faces_detected={int(faces_detected_raw)}). "
                        f"Escalated to likely_fake despite missing C2PA (raw linear fused={fused_prob:.4f})."
                    ),
                    calibration=calibration,
                )

            calibration.escalation_reason = "modality_conflict_suspicious_audio"
            return VerdictSummary(
                label="inconclusive",
                confidence=round(max(a_prob, w2v_score or 0.0) * 0.5 * effective_damping, 4),
                band="inconclusive",
                rationale=(
                    f"MODALITY_CONFLICT (suspicious_audio): Strong audio signal "
                    f"(audio_spectrogram={a_prob:.4f}{w2v_note}; noisy-OR={noisy_or:.4f}) "
                    f"disagrees with low video_face ({v_prob:.4f}, linear fused={fused_prob:.4f}). "
                    "Escalated out of likely_real to Unclear / Needs Review."
                ),
                calibration=calibration,
            )

        if strong_video_hit and a_prob < lower and fused_prob < lower:
            calibration.modality_conflict = True
            calibration.escalation_reason = "modality_conflict_suspicious_video"
            return VerdictSummary(
                label="inconclusive",
                confidence=round(v_prob * 0.5 * effective_damping, 4),
                band="inconclusive",
                rationale=(
                    f"MODALITY_CONFLICT (suspicious_video): Strong video_face signal ({v_prob:.4f}) "
                    f"disagrees with low audio_spectrogram ({a_prob:.4f}, linear fused={fused_prob:.4f}). "
                    "Escalated out of likely_real to Unclear / Needs Review."
                ),
                calibration=calibration,
            )

    # 6c. Independent C2PA AI-generator provenance escalation (without conflating with ML fused score)
    if c2pa_ai_gen:
        calibration.escalation_reason = "c2pa_ai_generator_provenance"
        gen_label = provenance.claim_generator or c2pa_ai_gen
        signer_note = f" (signer: {provenance.signer})" if provenance.signer else ""
        return VerdictSummary(
            label="likely_fake",
            confidence=round(max(0.75, fused_prob) * effective_damping, 4),
            band="fake_moderate",
            rationale=(
                f"C2PA_AI_PROVENANCE: C2PA Content Credentials explicitly identify AI generator "
                f"'{gen_label}'{signer_note} (status={provenance.status}). "
                f"Reported independently of raw ML fused score ({fused_prob:.4f})."
            ),
            calibration=calibration,
        )

    # 7. Calibrated decision bands when GPU / high-confidence detectors are active
    if lower <= fused_prob <= upper:
        return VerdictSummary(
            label="inconclusive",
            confidence=round(abs(fused_prob - 0.5) * 2.0 * effective_damping, 4),
            band="inconclusive",
            rationale=(
                f"Fused fake probability ({fused_prob:.2f}) falls within the calibrated "
                f"inconclusive band [{lower:.2f}, {upper:.2f}]"
                + (" (widened due to compression degradation)." if compression_degraded else ".")
            ),
            calibration=calibration,
        )

    if fused_prob > upper:
        # Never emit fake_high from a single uncorroborated modality
        band = "fake_high" if (fused_prob >= 0.85 and not single_modality) else "fake_moderate"
        return VerdictSummary(
            label="likely_fake",
            confidence=round(fused_prob * effective_damping, 4),
            band=band,
            rationale=(
                f"Fused fake probability ({fused_prob:.2f}) exceeds upper inconclusive "
                f"threshold ({upper:.2f})"
                + (
                    " (capped at fake_moderate: single-modality verdict without cross-modal corroboration)."
                    if single_modality
                    else "."
                )
            ),
            calibration=calibration,
        )

    band = "real_high" if (fused_prob <= 0.15 and not single_modality) else "real_moderate"
    return VerdictSummary(
        label="likely_real",
        confidence=round((1.0 - fused_prob) * effective_damping, 4),
        band=band,
        rationale=(
            f"Fused fake probability ({fused_prob:.2f}) is below lower inconclusive "
            f"threshold ({lower:.2f})."
        ),
        calibration=calibration,
    )
