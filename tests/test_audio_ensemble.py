"""Unit tests for Wav2Vec2VoiceAdapter, legacy AASIST demotion, and bonafide-gated ensemble."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from deepfakex.forensics import parse_ffprobe_metadata, run_ffprobe
from deepfakex.schemas import DetectorSignal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate_audio_ensemble import evaluate_ensemble_grid  # noqa: E402
from gpu_worker.adapters import (  # noqa: E402
    DEFAULT_WAV2VEC2_VOICE_MODEL,
    Wav2Vec2VoiceAdapter,
    combine_voice_ensemble,
)


def _make_audio_clip(target: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        check=True,
    )
    return target


def test_hf_symlink_warning_disabled_by_default() -> None:
    assert os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING") == "1"


def test_wav2vec2_adapter_label_and_legacy_aasist_demoted_to_telemetry(tmp_path: Path) -> None:
    clip = _make_audio_clip(tmp_path / "sample.wav")
    media = parse_ffprobe_metadata(run_ffprobe(clip), include_raw=False)

    class _FakeLegacyAASIST:
        def is_ready(self) -> bool:
            return True

        def infer(self, file_path: Path, media_obj, ffmpeg_bin=None):
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="ok",
                    backend="modal_gpu:cuda:aasist",
                    fake_probability=0.89,
                    confidence=0.80,
                ),
                None,
            )

    adapter = Wav2Vec2VoiceAdapter(
        model_id=DEFAULT_WAV2VEC2_VOICE_MODEL,
        legacy_aasist=_FakeLegacyAASIST(),  # type: ignore[arg-type]
    )
    adapter.device = "cuda"
    assert adapter.backend_label == "modal_gpu:cuda:wav2vec2_voice"

    # When primary Wav2Vec2 cannot load (e.g. PyTorch/transformers mismatch), legacy AASIST
    # must ONLY be recorded as secondary telemetry AND load_error must be surfaced in metrics.
    adapter._load_error = "PyTorch >= 2.6 required"
    adapter._load_model = lambda: None  # type: ignore[method-assign]
    sig, _ = adapter.infer(clip, media)
    assert sig.backend == "cpu_forensic_baseline"
    assert sig.confidence <= 0.25
    assert sig.metrics["load_error"] == "PyTorch >= 2.6 required"
    assert sig.metrics["legacy_aasist_score"] == 0.89
    assert "not used as veto" in sig.notes


def test_bonafide_gated_ensemble_blocks_mobile_fp_and_lifts_fake_recall() -> None:
    # Real WhatsApp mobile video: Wav2Vec2 strongly real (0.08), XLSR-SLS false positive (0.9092)
    mobile_score, mobile_meta = combine_voice_ensemble(
        primary_prob=0.08,
        secondary_prob=0.9092,
        mode="bonafide_gated",
        primary_weight=0.50,
        bonafide_gate=0.20,
    )
    assert mobile_meta["gated"] is True
    assert mobile_score == 0.08

    # Missed fake (e.g. audio2.wav): Wav2Vec2 borderline (0.45), XLSR-SLS strong fake (0.95)
    fake_score, fake_meta = combine_voice_ensemble(
        primary_prob=0.45,
        secondary_prob=0.95,
        mode="bonafide_gated",
        primary_weight=0.50,
        bonafide_gate=0.20,
    )
    assert fake_meta["gated"] is False
    assert fake_score == 0.70


def test_evaluate_ensemble_grid_ranks_zero_mobile_fpr_with_higher_tpr_first() -> None:
    report = {
        "per_model_files": {
            "garystafford/wav2vec2-deepfake-voice-detector": [
                {"filename": "r1.flac", "slice": "clean_real", "fake_score": 0.05, "latency_ms": 100.0},
                {"filename": "wa1.mp4", "slice": "mobile_real", "fake_score": 0.08, "latency_ms": 100.0},
                {"filename": "s1.m4a", "slice": "stress_real", "fake_score": 0.06, "latency_ms": 100.0},
                {"filename": "f1.wav", "slice": "fake", "fake_score": 0.90, "latency_ms": 100.0},
                {"filename": "f2.wav", "slice": "fake", "fake_score": 0.45, "latency_ms": 100.0},
            ],
            "SpeechAntiSpoofingBenchmarks/XLSR-SLS": [
                {"filename": "r1.flac", "slice": "clean_real", "fake_score": 0.04, "latency_ms": 50.0},
                {"filename": "wa1.mp4", "slice": "mobile_real", "fake_score": 0.91, "latency_ms": 50.0},
                {"filename": "s1.m4a", "slice": "stress_real", "fake_score": 0.05, "latency_ms": 50.0},
                {"filename": "f1.wav", "slice": "fake", "fake_score": 0.92, "latency_ms": 50.0},
                {"filename": "f2.wav", "slice": "fake", "fake_score": 0.95, "latency_ms": 50.0},
            ],
        }
    }

    ranked = evaluate_ensemble_grid(report, cutoff=0.65)
    top = ranked[0]
    assert top["model_id"].startswith("bonafide_gated")
    assert top["fpr_at_cutoff"]["mobile_real"] == 0.0
    assert top["fpr_at_cutoff"]["clean_real"] == 0.0
    assert top["tpr_fake_at_cutoff"] == 1.0


def test_wav2vec2_xlsr_weighted_ensemble_075_025_and_fallback(tmp_path: Path) -> None:
    clip = _make_audio_clip(tmp_path / "ensemble_test.wav")
    media = parse_ffprobe_metadata(run_ffprobe(clip), include_raw=False)

    class _FakeXLSR:
        model_id = "SpeechAntiSpoofingBenchmarks/XLSR-SLS"

        def is_ready(self) -> bool:
            return True

        def score_pcm(self, pcm):
            return 0.92

    adapter = Wav2Vec2VoiceAdapter(
        model_id=DEFAULT_WAV2VEC2_VOICE_MODEL,
        xlsr_sls=_FakeXLSR(),  # type: ignore[arg-type]
        ensemble_primary_weight=0.75,
    )
    adapter.device = "cuda"
    adapter._load_model = lambda: object()  # type: ignore[method-assign]
    adapter._score_primary_pcm = lambda wav, model: 0.60  # type: ignore[method-assign]

    sig, _ = adapter.infer(clip, media)
    assert sig.status == "ok"
    assert sig.backend == "modal_gpu:cuda:wav2vec2_xlsr_ensemble"
    # 0.75 * 0.60 + 0.25 * 0.92 = 0.45 + 0.23 = 0.68
    assert sig.fake_probability == 0.68
    assert sig.metrics["wav2vec2_score"] == 0.60
    assert sig.metrics["xlsr_sls_score"] == 0.92
    assert sig.metrics["ensemble_mode"] == "weighted"
    assert sig.metrics["primary_weight"] == 0.75

    # If XLSR-SLS is unavailable, gracefully falls back to primary Wav2Vec2 only
    adapter.xlsr_sls = None
    sig_primary, _ = adapter.infer(clip, media)
    assert sig_primary.backend == "modal_gpu:cuda:wav2vec2_voice"
    assert sig_primary.fake_probability == 0.60

