"""Phase 2 forensic detectors: compression quality, video/face, audio spectrogram, and lip-sync.

Provides real CPU signal extraction via FFmpeg + NumPy alongside a pluggable
remote GPU / PyTorch backend hook (Modal, RunPod, Cloud Run GPU, or future DESC SARAAB).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from deepfakex.schemas import ContainerMetadata, DetectorSignal

logger = logging.getLogger("deepfakex.detectors")

DEFAULT_GPU_CONNECT_TIMEOUT_SEC = 30.0
DEFAULT_GPU_READ_TIMEOUT_SEC = 240.0


class GPUBackendError(RuntimeError):
    """Raised when DEEPFAKEX_REQUIRE_GPU=1 and remote GPU inference fails or is unconfigured."""


def get_gpu_backend_url() -> str:
    """Resolve remote GPU worker URL from DEEPFAKEX_WORKER_URL (preferred) or DEEPFAKEX_GPU_BACKEND_URL."""
    return (
        os.environ.get("DEEPFAKEX_WORKER_URL", "").strip()
        or os.environ.get("DEEPFAKEX_GPU_BACKEND_URL", "").strip()
    )


def is_gpu_backend_configured() -> bool:
    return bool(get_gpu_backend_url())


def is_gpu_required() -> bool:
    return os.environ.get("DEEPFAKEX_REQUIRE_GPU", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def get_gpu_timeout_sec() -> float:
    raw = os.environ.get("DEEPFAKEX_GPU_TIMEOUT_SEC", "").strip()
    if not raw:
        return DEFAULT_GPU_READ_TIMEOUT_SEC
    try:
        value = float(raw)
        return value if value > 0 else DEFAULT_GPU_READ_TIMEOUT_SEC
    except ValueError:
        logger.warning(
            "Invalid DEEPFAKEX_GPU_TIMEOUT_SEC=%r; falling back to %.1fs",
            raw,
            DEFAULT_GPU_READ_TIMEOUT_SEC,
        )
        return DEFAULT_GPU_READ_TIMEOUT_SEC


def _resolve_ffmpeg(ffmpeg_bin: str | None = None) -> str | None:
    return ffmpeg_bin or shutil.which("ffmpeg")


def analyze_compression_quality(media: ContainerMetadata) -> DetectorSignal:
    """Assess compression degradation (e.g., WhatsApp/social CRF 32, 720p max)."""
    metrics: dict[str, Any] = {
        "container_bit_rate": media.bit_rate,
        "duration_sec": media.duration_sec,
        "video_stream_count": len(media.video_streams),
        "audio_stream_count": len(media.audio_streams),
    }

    quality_score = 1.0
    degradation_reasons: list[str] = []

    if media.video_streams:
        vs = media.video_streams[0]
        width = vs.width or 0
        height = vs.height or 0
        fps = vs.fps or 30.0
        v_bitrate = vs.bit_rate or media.bit_rate

        metrics.update(
            {
                "width": width,
                "height": height,
                "fps": fps,
                "video_bit_rate": v_bitrate,
            }
        )

        if width > 0 and height > 0 and v_bitrate:
            bppf = v_bitrate / max(1.0, float(width * height) * fps)
            metrics["bits_per_pixel_per_frame"] = round(bppf, 5)
            if bppf < 0.03:
                quality_score -= 0.45
                degradation_reasons.append(f"very_low_bppf({bppf:.4f})")
            elif bppf < 0.06:
                quality_score -= 0.25
                degradation_reasons.append(f"low_bppf({bppf:.4f})")

        if v_bitrate and v_bitrate < 650_000:
            quality_score -= 0.20
            degradation_reasons.append(f"low_video_bitrate({v_bitrate}bps)")

        if height and height <= 480:
            quality_score -= 0.15
            degradation_reasons.append(f"low_resolution({width}x{height})")

    if media.audio_streams:
        aud = media.audio_streams[0]
        audio_codec = (aud.codec_name or "").lower()
        lossy_audio = audio_codec in {"aac", "opus", "mp3", "amr_nb", "amr_wb", "vorbis"}
        social_compressed_audio = bool(
            lossy_audio and (aud.bit_rate is None or aud.bit_rate <= 128_000)
        )
        metrics["audio_codec"] = audio_codec or None
        metrics["audio_bit_rate"] = aud.bit_rate
        metrics["audio_sample_rate"] = aud.sample_rate
        metrics["lossy_audio"] = lossy_audio
        metrics["social_compressed_audio"] = social_compressed_audio
        if aud.bit_rate and aud.bit_rate <= 96_000:
            quality_score -= 0.15
            degradation_reasons.append(f"low_audio_bitrate({aud.bit_rate}bps)")
        elif social_compressed_audio:
            quality_score -= 0.10
            degradation_reasons.append(f"lossy_social_audio({audio_codec})")

    quality_score = round(max(0.1, min(1.0, quality_score)), 4)
    compression_degraded = quality_score < 0.70
    metrics["effective_quality_factor"] = quality_score
    metrics["compression_degraded"] = compression_degraded
    metrics["degradation_reasons"] = degradation_reasons

    return DetectorSignal(
        name="compression_quality",
        status="degraded" if compression_degraded else "ok",
        backend="ffprobe_compression_analyzer",
        fake_probability=None,  # Quality signal modulates calibration, not fake probability directly
        confidence=1.0,
        metrics=metrics,
        notes=(
            f"Heavy compression detected ({', '.join(degradation_reasons)}); "
            "inconclusive band will be widened."
            if compression_degraded
            else "Media quality sufficient for forensic feature extraction."
        ),
    )


def _extract_grayscale_frames(
    file_path: Path,
    ffmpeg_bin: str,
    width: int = 160,
    height: int = 120,
    fps: float = 2.0,
    max_frames: int = 40,
) -> np.ndarray | None:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(file_path),
        "-vf",
        f"fps={fps},scale={width}:{height}",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=30)
    if proc.returncode != 0 or not proc.stdout:
        return None

    frame_bytes = width * height
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames == 0:
        return None
    raw = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8)
    return raw.reshape((n_frames, height, width)).astype(np.float32) / 255.0


def _extract_mono_pcm(
    file_path: Path,
    ffmpeg_bin: str,
    sample_rate: int = 16000,
    max_seconds: int = 30,
) -> np.ndarray | None:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(file_path),
        "-t",
        str(max_seconds),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=30)
    if proc.returncode != 0 or not proc.stdout:
        return None

    usable = (len(proc.stdout) // 4) * 4
    if usable == 0:
        return None
    return np.frombuffer(proc.stdout[:usable], dtype=np.float32)


def analyze_video_face_cpu(
    file_path: Path,
    media: ContainerMetadata,
    ffmpeg_bin: str | None = None,
) -> tuple[DetectorSignal, np.ndarray | None]:
    """CPU baseline video/face spatial-temporal feature extractor (pre-GPU placeholder)."""
    if not media.video_streams:
        return (
            DetectorSignal(
                name="video_face",
                status="not_applicable",
                backend="cpu_forensic_baseline",
                fake_probability=None,
                confidence=0.0,
                notes="No video stream present.",
            ),
            None,
        )

    resolved = _resolve_ffmpeg(ffmpeg_bin)
    if not resolved:
        return (
            DetectorSignal(
                name="video_face",
                status="unavailable",
                backend="cpu_forensic_baseline",
                fake_probability=None,
                confidence=0.0,
                notes="ffmpeg is required to decode frames for video analysis.",
            ),
            None,
        )

    frames = _extract_grayscale_frames(file_path, resolved)
    if frames is None or len(frames) == 0:
        return (
            DetectorSignal(
                name="video_face",
                status="unavailable",
                backend="cpu_forensic_baseline",
                fake_probability=None,
                confidence=0.0,
                notes="Could not decode video frames.",
            ),
            None,
        )

    # Spatial high-frequency energy via discrete 2D Laplacian
    lap = (
        -4.0 * frames[:, 1:-1, 1:-1]
        + frames[:, :-2, 1:-1]
        + frames[:, 2:, 1:-1]
        + frames[:, 1:-1, :-2]
        + frames[:, 1:-1, 2:]
    )
    lap_var = float(np.mean(np.var(lap, axis=(1, 2))))
    temporal_diffs = np.abs(np.diff(frames, axis=0)) if len(frames) > 1 else np.zeros((1,))
    temporal_mean = float(np.mean(temporal_diffs))
    temporal_std = float(np.std(temporal_diffs))

    # Neutral baseline score (0.50) with low confidence until GPU neural weights are attached.
    return (
        DetectorSignal(
            name="video_face",
            status="ok",
            backend="cpu_forensic_baseline",
            fake_probability=0.5,
            confidence=0.20,
            metrics={
                "sampled_frames": int(len(frames)),
                "laplacian_variance": round(lap_var, 6),
                "temporal_diff_mean": round(temporal_mean, 6),
                "temporal_diff_std": round(temporal_std, 6),
            },
            notes=(
                "CPU spatial-temporal telemetry extracted. Attach a PyTorch GPU video/face "
                "model (e.g., Modal/RunPod/Cloud Run GPU or DESC SARAAB once released) "
                "for high-confidence neural scoring."
            ),
        ),
        frames,
    )


def analyze_audio_spectrogram_cpu(
    file_path: Path,
    media: ContainerMetadata,
    ffmpeg_bin: str | None = None,
) -> tuple[DetectorSignal, np.ndarray | None]:
    """CPU baseline audio spectrogram feature extractor (16 kHz mono STFT stats)."""
    if not media.audio_streams:
        return (
            DetectorSignal(
                name="audio_spectrogram",
                status="not_applicable",
                backend="cpu_forensic_baseline",
                fake_probability=None,
                confidence=0.0,
                notes="No audio stream present.",
            ),
            None,
        )

    resolved = _resolve_ffmpeg(ffmpeg_bin)
    if not resolved:
        return (
            DetectorSignal(
                name="audio_spectrogram",
                status="unavailable",
                backend="cpu_forensic_baseline",
                fake_probability=None,
                confidence=0.0,
                notes="ffmpeg is required to decode audio.",
            ),
            None,
        )

    pcm = _extract_mono_pcm(file_path, resolved, sample_rate=16000)
    if pcm is None or len(pcm) < 512:
        return (
            DetectorSignal(
                name="audio_spectrogram",
                status="unavailable",
                backend="cpu_forensic_baseline",
                fake_probability=None,
                confidence=0.0,
                notes="Could not decode sufficient audio samples.",
            ),
            None,
        )

    frame_len = 512
    hop = 256
    n_frames = max(1, (len(pcm) - frame_len) // hop + 1)
    window = np.hanning(frame_len).astype(np.float32)

    mags = []
    rms_vals = []
    for i in range(min(n_frames, 400)):
        start = i * hop
        seg = pcm[start : start + frame_len]
        if len(seg) < frame_len:
            break
        rms_vals.append(float(np.sqrt(np.mean(seg * seg))))
        spec = np.abs(np.fft.rfft(seg * window)) + 1e-8
        mags.append(spec)

    spec_mat = np.asarray(mags, dtype=np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / 16000.0)
    high_mask = freqs >= 6000.0
    total_energy = float(np.sum(spec_mat)) + 1e-8
    hf_ratio = float(np.sum(spec_mat[:, high_mask]) / total_energy)

    # Geometric mean / arithmetic mean spectral flatness
    log_mean = np.mean(np.log(spec_mat), axis=1)
    arith_mean = np.mean(spec_mat, axis=1)
    flatness = float(np.mean(np.exp(log_mean) / (arith_mean + 1e-8)))

    rms_arr = np.asarray(rms_vals, dtype=np.float32)
    silence_ratio = float(np.mean(rms_arr < 0.01))

    return (
        DetectorSignal(
            name="audio_spectrogram",
            status="ok",
            backend="cpu_forensic_baseline",
            fake_probability=0.5,
            confidence=0.20,
            metrics={
                "sample_rate": 16000,
                "analyzed_seconds": round(len(pcm) / 16000.0, 2),
                "high_freq_energy_ratio_6khz": round(hf_ratio, 5),
                "spectral_flatness": round(flatness, 5),
                "silence_ratio": round(silence_ratio, 4),
                "rms_mean": round(float(np.mean(rms_arr)), 5),
            },
            notes=(
                "CPU spectrogram telemetry extracted. Wire a PyTorch audio anti-spoofing "
                "model (e.g., AASIST / RawNet2 on GPU backend) for neural voice-clone scoring."
            ),
        ),
        pcm,
    )


def analyze_lip_sync_cpu(
    frames: np.ndarray | None,
    pcm: np.ndarray | None,
    sample_rate: int = 16000,
) -> DetectorSignal:
    """Coarse CPU baseline audio-visual motion correlation over the lower-center frame region."""
    if frames is None or pcm is None or len(frames) < 3 or len(pcm) < sample_rate // 2:
        return DetectorSignal(
            name="lip_sync",
            status="not_applicable",
            backend="cpu_forensic_baseline",
            fake_probability=None,
            confidence=0.0,
            notes="Requires both video (>=3 sampled frames) and audio streams.",
        )

    # Lower-center ROI as a coarse mouth-region proxy when no face detector is active
    _, h, w = frames.shape
    roi = frames[:, int(h * 0.5) : int(h * 0.9), int(w * 0.25) : int(w * 0.75)]
    visual_motion = np.mean(np.abs(np.diff(roi, axis=0)), axis=(1, 2))

    # Align audio RMS buckets to visual_motion length
    buckets = np.array_split(pcm, len(visual_motion))
    audio_energy = np.asarray(
        [float(np.sqrt(np.mean(b * b))) if len(b) else 0.0 for b in buckets],
        dtype=np.float32,
    )

    if float(np.std(visual_motion)) < 1e-6 or float(np.std(audio_energy)) < 1e-6:
        corr = 0.0
    else:
        corr = float(np.corrcoef(visual_motion, audio_energy)[0, 1])
        if np.isnan(corr):
            corr = 0.0

    return DetectorSignal(
        name="lip_sync",
        status="ok",
        backend="cpu_forensic_baseline",
        fake_probability=0.5,
        confidence=0.15,
        metrics={
            "aligned_steps": int(len(visual_motion)),
            "av_energy_correlation": round(corr, 4),
        },
        notes=(
            "Coarse lower-center AV motion/energy correlation computed. "
            "Wire SyncNet/PyTorch lip-sync on the GPU backend for phoneme-level sync scoring."
        ),
    )


def query_remote_gpu_backend(
    file_path: Path,
    backend_url: str,
    timeout_sec: float | None = None,
    require_gpu: bool = False,
) -> list[DetectorSignal] | None:
    """Delegate PyTorch video/audio/lip-sync inference to Modal/RunPod/Cloud Run GPU.

    Uses connect=30s and read=DEEPFAKEX_GPU_TIMEOUT_SEC (default 240s). Logs explicit
    error details before falling back to cpu_forensic_baseline, or raises GPUBackendError
    when require_gpu=True.
    """
    endpoint = backend_url.rstrip("/") + "/infer"
    read_timeout = timeout_sec if timeout_sec is not None else get_gpu_timeout_sec()
    timeout = httpx.Timeout(
        connect=DEFAULT_GPU_CONNECT_TIMEOUT_SEC,
        read=read_timeout,
        write=60.0,
        pool=DEFAULT_GPU_CONNECT_TIMEOUT_SEC,
    )

    headers: dict[str, str] = {}
    api_key = os.environ.get("DEEPFAKEX_GPU_BACKEND_TOKEN", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    error_reason: str | None = None
    try:
        with file_path.open("rb") as handle:
            resp = httpx.post(
                endpoint,
                files={"file": (file_path.name, handle, "application/octet-stream")},
                headers=headers,
                timeout=timeout,
            )
        resp.raise_for_status()
        payload = resp.json()
        raw_signals = payload.get("signals") if isinstance(payload, dict) else None
        if not isinstance(raw_signals, list):
            error_reason = (
                f"Remote GPU backend {endpoint} returned unexpected JSON payload "
                f"(missing 'signals' list): {str(payload)[:300]}"
            )
        else:
            return [DetectorSignal.model_validate(item) for item in raw_signals]
    except httpx.HTTPStatusError as exc:
        body_snippet = (exc.response.text or "").strip().replace("\n", " ")[:400]
        error_reason = (
            f"Remote GPU backend {endpoint} returned HTTP {exc.response.status_code}: "
            f"{body_snippet or '<empty body>'}"
        )
    except httpx.TimeoutException as exc:
        error_reason = (
            f"Remote GPU backend {endpoint} timed out ({type(exc).__name__}: "
            f"connect={DEFAULT_GPU_CONNECT_TIMEOUT_SEC:.0f}s, read={read_timeout:.0f}s): {exc}"
        )
    except Exception as exc:  # noqa: BLE001
        error_reason = (
            f"Remote GPU backend {endpoint} request failed ({type(exc).__name__}): {exc}"
        )

    if require_gpu:
        logger.error("%s (DEEPFAKEX_REQUIRE_GPU=1; aborting instead of CPU fallback)", error_reason)
        raise GPUBackendError(error_reason)

    logger.warning("%s — falling back to cpu_forensic_baseline", error_reason)
    return None


_LOCAL_NEURAL_CACHE: dict[str, Any] = {}


def is_local_neural_enabled() -> bool:
    return os.environ.get("DEEPFAKEX_LOCAL_NEURAL", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _run_local_neural_detectors(
    file_path: Path,
    media: ContainerMetadata,
    ffmpeg_bin: str | None = None,
) -> list[DetectorSignal] | None:
    """Run FTCN + Wav2Vec2/XLSR-SLS locally on CPU ($0.00, zero Modal GPU calls)."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from gpu_worker.adapters import (  # type: ignore[import-not-found]
            AASISTAdapter,
            FTCNAdapter,
            Wav2Vec2VoiceAdapter,
            XLSRSLSONNXAdapter,
            resolve_checkpoint_path,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local neural adapters unavailable (%s); using CPU baseline.", exc)
        return None

    if "ftcn" not in _LOCAL_NEURAL_CACHE:
        refs_raw = os.environ.get("DEEPFAKEX_REFS_DIR", "").strip()
        refs_dir = Path(refs_raw).expanduser() if refs_raw else None
        weights_raw = os.environ.get("DEEPFAKEX_WEIGHTS_DIR", "").strip()
        weights_dir = Path(weights_raw).expanduser() if weights_raw else (repo_root / "outputs" / "weights")

        ftcn_ckpt = resolve_checkpoint_path("ftcn_tt", weights_dir=weights_dir, refs_dir=refs_dir)
        aasist_ckpt = resolve_checkpoint_path("aasist", weights_dir=weights_dir, refs_dir=refs_dir)
        _LOCAL_NEURAL_CACHE["ftcn"] = FTCNAdapter(checkpoint_path=ftcn_ckpt, refs_dir=refs_dir)
        legacy_aasist = AASISTAdapter(checkpoint_path=aasist_ckpt, refs_dir=refs_dir)
        xlsr_sls = XLSRSLSONNXAdapter(
            model_id=os.environ.get("XLSR_SLS_MODEL", "SpeechAntiSpoofingBenchmarks/XLSR-SLS"),
            cache_dir=os.environ.get("WAV2VEC2_CACHE_DIR", "").strip() or None,
        )
        _LOCAL_NEURAL_CACHE["voice"] = Wav2Vec2VoiceAdapter(
            model_id=os.environ.get("WAV2VEC2_VOICE_MODEL", "garystafford/wav2vec2-deepfake-voice-detector"),
            cache_dir=os.environ.get("WAV2VEC2_CACHE_DIR", "").strip() or None,
            legacy_aasist=legacy_aasist,
            xlsr_sls=xlsr_sls,
            ensemble_mode=os.environ.get("VOICE_ENSEMBLE_MODE", "weighted"),
            primary_weight=float(os.environ.get("VOICE_ENSEMBLE_PRIMARY_WEIGHT", "0.75")),
        )

    ftcn: Any = _LOCAL_NEURAL_CACHE["ftcn"]
    voice: Any = _LOCAL_NEURAL_CACHE["voice"]
    video_sig, gray_frames = ftcn.infer(file_path, media, ffmpeg_bin=ffmpeg_bin)
    audio_sig, pcm = voice.infer(file_path, media, ffmpeg_bin=ffmpeg_bin)
    lip_sig = analyze_lip_sync_cpu(gray_frames, pcm)
    return [video_sig, audio_sig, lip_sig]


def run_detectors(
    file_path: Path,
    media: ContainerMetadata,
    ffmpeg_bin: str | None = None,
) -> list[DetectorSignal]:
    """Run compression analysis plus remote GPU, local free CPU neural, or CPU baseline detectors."""
    signals: list[DetectorSignal] = [analyze_compression_quality(media)]

    backend_url = get_gpu_backend_url()
    require_gpu = is_gpu_required()

    if require_gpu and not backend_url:
        msg = (
            "DEEPFAKEX_REQUIRE_GPU=1 is set, but neither DEEPFAKEX_WORKER_URL "
            "nor DEEPFAKEX_GPU_BACKEND_URL is configured."
        )
        logger.error(msg)
        raise GPUBackendError(msg)

    if backend_url:
        remote_signals = query_remote_gpu_backend(
            file_path,
            backend_url,
            require_gpu=require_gpu,
        )
        if remote_signals:
            signals.extend(remote_signals)
            return signals

    if is_local_neural_enabled():
        local_neural_signals = _run_local_neural_detectors(file_path, media, ffmpeg_bin=ffmpeg_bin)
        if local_neural_signals:
            signals.extend(local_neural_signals)
            return signals

    video_sig, frames = analyze_video_face_cpu(file_path, media, ffmpeg_bin=ffmpeg_bin)
    audio_sig, pcm = analyze_audio_spectrogram_cpu(file_path, media, ffmpeg_bin=ffmpeg_bin)
    lip_sig = analyze_lip_sync_cpu(frames, pcm)

    signals.extend([video_sig, audio_sig, lip_sig])
    return signals
