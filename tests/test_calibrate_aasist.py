"""Unit and integration tests for slice-aware AASIST calibration and FFmpeg audio stress generator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from calibrate_aasist_local import (  # noqa: E402
    classify_slice,
    compute_roc_auc,
    summarize_calibration,
)
from generate_audio_stress_set import generate_audio_stress_variants  # noqa: E402


def test_compute_roc_auc_perfect_and_overlap() -> None:
    assert compute_roc_auc([0.1, 0.2, 0.3], [0.8, 0.9]) == 1.0
    assert compute_roc_auc([0.5], [0.5]) == 0.5
    assert compute_roc_auc([], [0.9]) is None


def test_classify_slice_breaks_out_clean_real_vs_mobile_real() -> None:
    assert classify_slice(Path("61-70968-0002.flac"), "real") == "clean_real"
    assert classify_slice(Path("61-70968-0003.flac"), "real") == "clean_real"
    assert classify_slice(Path("WhatsApp Video 2026-12-29 at 7.27.39 PM.mp4"), "real") == "mobile_real"
    assert classify_slice(Path("VID_20261230_010755.mp4"), "real") == "mobile_real"
    assert classify_slice(Path("audio1.wav"), "fake") == "fake"


def test_summarize_calibration_breaks_out_clean_mobile_and_per_fake_slices() -> None:
    rows = [
        {"filename": "61-70968-0002.flac", "label": "real", "aasist_score": 0.12, "audio_codec": "flac", "sample_rate": 16000},
        {"filename": "61-70968-0003.flac", "label": "real", "aasist_score": 0.18, "audio_codec": "flac", "sample_rate": 16000},
        {"filename": "WhatsApp Video 1.mp4", "label": "real", "aasist_score": 0.86, "audio_codec": "aac", "sample_rate": 48000},
        {"filename": "WhatsApp Video 2.mp4", "label": "real", "aasist_score": 0.90, "audio_codec": "aac", "sample_rate": 48000},
        {"filename": "audio1.wav", "label": "fake", "aasist_score": 0.78, "audio_codec": "pcm_s16le", "sample_rate": 44100},
        {"filename": "audio2.wav", "label": "fake", "aasist_score": 0.20, "audio_codec": "pcm_s16le", "sample_rate": 44100},
    ]

    summary = summarize_calibration(rows, cutoff=0.65)
    assert summary["clean_real"]["count"] == 2
    assert summary["mobile_real"]["count"] == 2
    assert summary["fake"]["count"] == 2

    # Clean real has 0% FPR at 0.65, while mobile_real has 100% FPR at 0.65
    assert summary["fpr_clean_real_at_cutoff"] == 0.0
    assert summary["fpr_mobile_real_at_cutoff"] == 1.0
    assert summary["tpr_at_cutoff"] == 0.5

    # Separate ROC-AUC exposes the clean vs mobile domain split clearly
    assert summary["roc_auc_clean_real_vs_fake"] == 1.0
    assert summary["roc_auc_mobile_real_vs_fake"] == 0.0
    assert summary["roc_auc"] == 0.5

    # Per-fake list is sorted highest -> lowest
    assert [f["filename"] for f in summary["per_fake"]] == ["audio1.wav", "audio2.wav"]
    assert summary["per_fake"][0]["flagged_at_cutoff"] is True
    assert summary["per_fake"][1]["flagged_at_cutoff"] is False


def test_generate_audio_stress_variants_creates_aac_and_narrowband_with_manifest(
    tmp_path: Path,
) -> None:
    in_dir = tmp_path / "real_audio"
    out_dir = tmp_path / "stress_audio"
    in_dir.mkdir()

    src_flac = in_dir / "clean_sample.flac"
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
            "flac",
            str(src_flac),
        ],
        check=True,
    )

    entries = generate_audio_stress_variants(
        input_dir=in_dir,
        output_dir=out_dir,
        profiles=(
            "whatsapp_aac_48k_64k",
            "social_mp3_44k_96k",
            "social_opus_48k_48k",
            "webrtc_webm_opus_48k_48k",
            "narrowband_8k",
        ),
    )
    assert len(entries) == 5
    by_profile = {e["profile"]: e for e in entries}

    assert by_profile["whatsapp_aac_48k_64k"]["audio_codec"] == "aac"
    assert by_profile["whatsapp_aac_48k_64k"]["sample_rate"] == 48000
    assert by_profile["social_mp3_44k_96k"]["audio_codec"] == "mp3"
    assert by_profile["social_mp3_44k_96k"]["sample_rate"] == 44100
    assert by_profile["social_opus_48k_48k"]["audio_codec"] == "opus"
    assert by_profile["webrtc_webm_opus_48k_48k"]["audio_codec"] == "opus"
    assert by_profile["narrowband_8k"]["sample_rate"] == 8000

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 5
