"""Deterministic, CPU-only mathematical forensic telemetry (shadow-only).

This module provides five additive, unit-testable forensic calculations:
1. Log-Odds / Bayesian Fusion (`log_odds_fusion`)
2. Disagreement & Entropy Index (`disagreement_metrics`)
3. Dempster-Shafer Evidence Combination (`dempster_shafer_combine`)
4. Conformal Risk-Gating Flag (`conformal_prediction_set`)
5. 2D FFT High-Frequency Energy Ratio (`fft_high_freq_ratio`)

IMPORTANT: All outputs are strictly shadow telemetry and NEVER alter
`verdict.label`, `verdict.band`, `verdict.fused_fake_probability`, or any
operating cutoff / escalation rule.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from deepfakex.schemas import (
    ContainerMetadata,
    DetectorSignal,
    ProvenanceSummary,
    VerdictSummary,
)

EPS: float = 1e-6


def is_math_telemetry_enabled() -> bool:
    """Check DEEPFAKEX_ENABLE_MATH_TELEMETRY env flag (enabled by default; '0' disables)."""
    raw = os.getenv("DEEPFAKEX_ENABLE_MATH_TELEMETRY", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _clip_prob(p: float, eps: float = EPS) -> float:
    val = float(p)
    if not math.isfinite(val):
        return 0.5
    return min(1.0 - eps, max(eps, val))


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def log_odds_fusion(
    p_video: float | None,
    p_audio: float | None,
    w_video: float = 0.55,
    w_audio: float = 0.45,
    b0: float = 0.0,
    beta_no_c2pa: float = 0.0,
    c2pa_missing: bool = False,
    eps: float = EPS,
) -> dict[str, float]:
    """Combine calibrated probabilities in log-odds space with numerical clipping."""
    s_logit = float(b0) + (float(beta_no_c2pa) if c2pa_missing else 0.0)
    if p_video is not None:
        pv = _clip_prob(p_video, eps)
        s_logit += float(w_video) * math.log(pv / (1.0 - pv))
    if p_audio is not None:
        pa = _clip_prob(p_audio, eps)
        s_logit += float(w_audio) * math.log(pa / (1.0 - pa))
    p_bayesian = _stable_sigmoid(s_logit)
    return {
        "s_logit": round(s_logit, 6),
        "p_bayesian": round(p_bayesian, 6),
    }


def disagreement_metrics(
    p_audio: float | None,
    p_wav2vec2: float | None,
    p_xlsr: float | None,
    p_video: float | None,
    eps: float = EPS,
) -> dict[str, float | None]:
    """Compute binary Shannon entropy of audio score plus intra-audio and cross-modal deltas."""
    audio_entropy: float | None = None
    if p_audio is not None:
        pa = _clip_prob(p_audio, eps)
        audio_entropy = round(-(pa * math.log(pa) + (1.0 - pa) * math.log(1.0 - pa)), 6)

    audio_delta: float | None = None
    if p_wav2vec2 is not None and p_xlsr is not None:
        audio_delta = round(abs(_clip_prob(p_wav2vec2, eps) - _clip_prob(p_xlsr, eps)), 6)

    cross_candidates: list[float] = []
    if p_video is not None:
        cross_candidates.append(_clip_prob(p_video, eps))
    if p_wav2vec2 is not None:
        cross_candidates.append(_clip_prob(p_wav2vec2, eps))
    if p_xlsr is not None:
        cross_candidates.append(_clip_prob(p_xlsr, eps))
    if len(cross_candidates) < 2 and p_audio is not None and p_wav2vec2 is None and p_xlsr is None:
        cross_candidates.append(_clip_prob(p_audio, eps))

    cross_modal_delta: float | None = (
        round(max(cross_candidates) - min(cross_candidates), 6)
        if len(cross_candidates) >= 2
        else None
    )

    return {
        "audio_entropy": audio_entropy,
        "audio_delta": audio_delta,
        "cross_modal_delta": cross_modal_delta,
    }


def _prob_to_bpa(
    p: float | None,
    reliability: float = 0.85,
    eps: float = EPS,
) -> tuple[float, float, float]:
    """Map a probability into a Dempster-Shafer BPA (m_fake, m_real, m_uncertain)."""
    if p is None:
        return (0.0, 0.0, 1.0)
    pc = _clip_prob(p, eps)
    r = max(0.0, min(1.0, float(reliability)))
    m_fake = r * pc
    m_real = r * (1.0 - pc)
    m_unc = max(0.0, 1.0 - m_fake - m_real)
    return (m_fake, m_real, m_unc)


def dempster_shafer_combine(
    p_video: float | None,
    p_audio: float | None,
    r_video: float = 0.85,
    r_audio: float = 0.85,
    eps: float = EPS,
) -> dict[str, float]:
    """Combine video and audio BPAs using Dempster's rule of combination."""
    m1_fake, m1_real, m1_unc = _prob_to_bpa(p_video, reliability=r_video, eps=eps)
    m2_fake, m2_real, m2_unc = _prob_to_bpa(p_audio, reliability=r_audio, eps=eps)

    conflict_k = m1_fake * m2_real + m1_real * m2_fake
    denom = max(1.0 - conflict_k, eps)

    m_fake = (m1_fake * m2_fake + m1_fake * m2_unc + m1_unc * m2_fake) / denom
    m_real = (m1_real * m2_real + m1_real * m2_unc + m1_unc * m2_real) / denom
    m_unc = (m1_unc * m2_unc) / denom

    return {
        "m_fake": round(m_fake, 6),
        "m_real": round(m_real, 6),
        "m_uncertain": round(m_unc, 6),
        "conflict_k": round(conflict_k, 6),
    }


def conformal_prediction_set(
    p_fused: float | None,
    q: float | None = None,
    eps: float = EPS,
) -> dict[str, Any]:
    """Compute conformal prediction set and risk-gating label for a calibration quantile q."""
    if q is None or p_fused is None:
        return {
            "q": float(q) if isinstance(q, (int, float)) else None,
            "prediction_set": [],
            "gate_label": "uncalibrated",
        }

    pc = _clip_prob(p_fused, eps)
    q_val = float(q)
    s_fake = 1.0 - pc
    s_real = pc

    prediction_set: list[str] = []
    if s_fake <= q_val:
        prediction_set.append("fake")
    if s_real <= q_val:
        prediction_set.append("real")

    if prediction_set == ["fake"]:
        gate_label = "likely_fake"
    elif prediction_set == ["real"]:
        gate_label = "likely_real"
    else:
        gate_label = "inconclusive_escalate"

    return {
        "q": round(q_val, 6),
        "prediction_set": prediction_set,
        "gate_label": gate_label,
    }


def fft_high_freq_ratio(
    face_crops: Sequence[np.ndarray],
    max_frames: int = 8,
    radius_ratio: float = 0.25,
    eps: float = EPS,
) -> dict[str, Any]:
    """Compute 2D FFT high-frequency energy ratio R_hf over up to max_frames evenly spaced crops."""
    if not face_crops or max_frames <= 0:
        return {"frames_sampled": 0, "mean_r_hf": None, "std_r_hf": None}

    n = len(face_crops)
    if n <= max_frames:
        indices = list(range(n))
    else:
        indices = sorted({int(round(i * (n - 1) / (max_frames - 1))) for i in range(max_frames)})

    ratios: list[float] = []
    for idx in indices:
        crop = np.asarray(face_crops[idx])
        if crop.ndim == 3:
            if crop.shape[2] >= 3:
                gray = (
                    0.299 * crop[:, :, 0].astype(np.float32)
                    + 0.587 * crop[:, :, 1].astype(np.float32)
                    + 0.114 * crop[:, :, 2].astype(np.float32)
                )
            else:
                gray = crop[:, :, 0].astype(np.float32)
        elif crop.ndim == 2:
            gray = crop.astype(np.float32)
        else:
            continue

        h, w = gray.shape
        if h < 2 or w < 2:
            continue

        f_shift = np.fft.fftshift(np.fft.fft2(gray))
        power = np.abs(f_shift) ** 2
        total_energy = float(power.sum())

        cy, cx = h / 2.0, w / 2.0
        yy, xx = np.ogrid[:h, :w]
        dist_sq = (yy - cy) ** 2 + (xx - cx) ** 2
        radius = float(radius_ratio) * float(min(h, w))
        omega_high = dist_sq > (radius * radius)

        hf_energy = float(power[omega_high].sum())
        ratios.append(hf_energy / (total_energy + eps))

    if not ratios:
        return {"frames_sampled": 0, "mean_r_hf": None, "std_r_hf": None}

    arr = np.asarray(ratios, dtype=np.float64)
    return {
        "frames_sampled": len(ratios),
        "mean_r_hf": round(float(arr.mean()), 6),
        "std_r_hf": round(float(arr.std()), 6),
    }


def extract_face_crops_for_fft(
    file_path: Path | None,
    media: ContainerMetadata | None,
    overlay_tracks: list[dict[str, Any]] | None,
    max_frames: int = 8,
    ffmpeg_bin: str | None = None,
) -> list[np.ndarray]:
    """Decode up to max_frames grayscale frames via ffmpeg and crop using locked YuNet boxes."""
    if file_path is None or not file_path.is_file() or media is None or not media.video_streams:
        return []

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        return []

    v0 = media.video_streams[0]
    width = v0.width
    height = v0.height
    if not width or not height or width <= 0 or height <= 0:
        return []

    # Scale down large frames modestly while preserving aspect ratio for fast CPU FFT
    max_dim = 320
    if max(width, height) > max_dim:
        scale = max_dim / float(max(width, height))
        out_w = max(16, int(round(width * scale)) // 2 * 2)
        out_h = max(16, int(round(height * scale)) // 2 * 2)
    else:
        out_w = int(width)
        out_h = int(height)

    duration = media.duration_sec or 0.0
    if duration > 0.25:
        sample_fps = max(0.25, min(2.0, max_frames / duration))
    else:
        sample_fps = 2.0

    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(file_path),
        "-vf",
        f"fps={sample_fps:.4f},scale={out_w}:{out_h}",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=15,
            check=False,
        )
    except Exception:
        return []

    if proc.returncode != 0 or not proc.stdout:
        return []

    frame_bytes = out_w * out_h
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames <= 0:
        return []

    raw_buf = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8)
    frames = raw_buf.reshape((n_frames, out_h, out_w))

    # Reuse locked YuNet normalized bounding boxes [x1, y1, x2, y2] when available
    valid_boxes: list[list[float]] = []
    if isinstance(overlay_tracks, list):
        for tr in overlay_tracks:
            box = tr.get("box") if isinstance(tr, dict) else None
            if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                valid_boxes.append([float(v) for v in box])

    crops: list[np.ndarray] = []
    for i in range(n_frames):
        frame = frames[i]
        if valid_boxes:
            box_idx = int(round(i * (len(valid_boxes) - 1) / max(1, n_frames - 1))) if n_frames > 1 else 0
            x1n, y1n, x2n, y2n = valid_boxes[min(box_idx, len(valid_boxes) - 1)]
            x1 = max(0, min(out_w - 2, int(round(x1n * out_w))))
            y1 = max(0, min(out_h - 2, int(round(y1n * out_h))))
            x2 = max(x1 + 2, min(out_w, int(round(x2n * out_w))))
            y2 = max(y1 + 2, min(out_h, int(round(y2n * out_h))))
            crops.append(frame[y1:y2, x1:x2])
        else:
            crops.append(frame)

    return crops


def compute_math_forensics(
    provenance: ProvenanceSummary,
    signals: list[DetectorSignal],
    verdict: VerdictSummary,
    file_path: Path | None = None,
    media: ContainerMetadata | None = None,
    ffmpeg_bin: str | None = None,
    conformal_q: float | None = None,
) -> dict[str, Any]:
    """Compute all 5 deterministic shadow-only math forensic signals without altering verdict."""
    vf = next((s for s in signals if s.name == "video_face"), None)
    au = next((s for s in signals if s.name == "audio_spectrogram"), None)

    p_video = (
        float(vf.fake_probability)
        if vf is not None and vf.status == "ok" and vf.fake_probability is not None
        else None
    )
    p_audio = (
        float(au.fake_probability)
        if au is not None and au.status == "ok" and au.fake_probability is not None
        else None
    )

    au_metrics = (au.metrics if au is not None and au.metrics else {})
    w2v_raw = au_metrics.get("wav2vec2_score", au_metrics.get("primary_prob"))
    xlsr_raw = au_metrics.get("xlsr_sls_score")
    p_wav2vec2 = float(w2v_raw) if isinstance(w2v_raw, (int, float)) else None
    p_xlsr = float(xlsr_raw) if isinstance(xlsr_raw, (int, float)) else None

    r_video = float(vf.confidence) if vf is not None and vf.confidence > 0 else 0.85
    r_audio = float(au.confidence) if au is not None and au.confidence > 0 else 0.85

    c2pa_missing = not bool(provenance.c2pa_present)

    # Resolve optional conformal quantile from argument or env var
    q_val = conformal_q
    if q_val is None:
        env_q = os.getenv("DEEPFAKEX_CONFORMAL_Q", "").strip()
        if env_q:
            try:
                q_val = float(env_q)
            except ValueError:
                q_val = None

    log_odds = log_odds_fusion(
        p_video=p_video,
        p_audio=p_audio,
        w_video=0.55,
        w_audio=0.45,
        b0=0.0,
        beta_no_c2pa=0.0,
        c2pa_missing=c2pa_missing,
    )
    disagreement = disagreement_metrics(
        p_audio=p_audio,
        p_wav2vec2=p_wav2vec2,
        p_xlsr=p_xlsr,
        p_video=p_video,
    )
    ds_result = dempster_shafer_combine(
        p_video=p_video,
        p_audio=p_audio,
        r_video=r_video,
        r_audio=r_audio,
    )

    p_for_conformal = (
        verdict.calibration.fused_fake_probability
        if verdict.calibration.fused_fake_probability is not None
        else log_odds["p_bayesian"]
    )
    conformal = conformal_prediction_set(p_fused=p_for_conformal, q=q_val)

    vf_metrics = (vf.metrics if vf is not None and vf.metrics else {})
    overlay_tracks = vf_metrics.get("overlay_tracks") if isinstance(vf_metrics.get("overlay_tracks"), list) else None
    crops = extract_face_crops_for_fft(
        file_path=file_path,
        media=media,
        overlay_tracks=overlay_tracks,
        max_frames=8,
        ffmpeg_bin=ffmpeg_bin,
    )
    fft_result = fft_high_freq_ratio(crops, max_frames=8)

    return {
        "mode": "shadow_only",
        "note": "Does not alter verdict or fused_fake_probability",
        "log_odds_fusion": log_odds,
        "disagreement_metrics": disagreement,
        "dempster_shafer": ds_result,
        "conformal_gate": conformal,
        "fft_high_freq_ratio": fft_result,
    }
