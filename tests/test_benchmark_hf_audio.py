"""Unit tests for scripts/benchmark_hf_audio_local.py (label mapping, slice collection, metrics)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_hf_audio_local import (  # noqa: E402
    collect_benchmark_files,
    resolve_fake_class_index,
    summarize_model_benchmark,
)


def test_resolve_fake_class_index_handles_both_orderings() -> None:
    assert resolve_fake_class_index({0: "real", 1: "fake"}) == 1
    assert resolve_fake_class_index({0: "spoof", 1: "bonafide"}) == 0
    assert resolve_fake_class_index({0: "FAKE", 1: "REAL"}) == 0
    assert resolve_fake_class_index({0: "authentic", 1: "other"}) == 1


def test_collect_benchmark_files_includes_calibration_and_stress(tmp_path: Path) -> None:
    cal = tmp_path / "calibration"
    (cal / "real_audio").mkdir(parents=True)
    (cal / "fake_audio").mkdir(parents=True)
    (cal / "stress_audio").mkdir(parents=True)

    (cal / "real_audio" / "61-70968-0000.flac").write_bytes(b"x")
    (cal / "real_audio" / "WhatsApp Video 1.mp4").write_bytes(b"x")
    (cal / "fake_audio" / "audio1.wav").write_bytes(b"x")
    (cal / "stress_audio" / "61-70968-0000_whatsapp_aac_48k_64k.m4a").write_bytes(b"x")

    collected = collect_benchmark_files(cal)
    by_name = {p.name: sl for p, sl in collected}
    assert by_name["61-70968-0000.flac"] == "clean_real"
    assert by_name["WhatsApp Video 1.mp4"] == "mobile_real"
    assert by_name["audio1.wav"] == "fake"
    assert by_name["61-70968-0000_whatsapp_aac_48k_64k.m4a"] == "stress_real"


def test_summarize_model_benchmark_reports_per_slice_auc_fpr_tpr_and_latency() -> None:
    rows = [
        {"filename": "r1.flac", "slice": "clean_real", "fake_score": 0.05, "latency_ms": 120.0},
        {"filename": "r2.flac", "slice": "clean_real", "fake_score": 0.15, "latency_ms": 140.0},
        {"filename": "m1.mp4", "slice": "mobile_real", "fake_score": 0.25, "latency_ms": 200.0},
        {"filename": "s1.m4a", "slice": "stress_real", "fake_score": 0.30, "latency_ms": 160.0},
        {"filename": "f1.wav", "slice": "fake", "fake_score": 0.90, "latency_ms": 150.0},
        {"filename": "f2.wav", "slice": "fake", "fake_score": 0.85, "latency_ms": 170.0},
    ]

    summary = summarize_model_benchmark("test/model", rows, cutoff=0.65)
    assert summary["roc_auc"]["overall_real_vs_fake"] == 1.0
    assert summary["roc_auc"]["clean_real_vs_fake"] == 1.0
    assert summary["roc_auc"]["mobile_real_vs_fake"] == 1.0
    assert summary["roc_auc"]["stress_real_vs_fake"] == 1.0
    assert summary["tpr_fake_at_cutoff"] == 1.0
    assert summary["fpr_at_cutoff"]["clean_real"] == 0.0
    assert summary["fpr_at_cutoff"]["mobile_real"] == 0.0
    assert summary["fpr_at_cutoff"]["stress_real"] == 0.0
    assert summary["latency_ms"]["mean"] == 156.7
    assert summary["latency_ms"]["p95"] >= 190.0
