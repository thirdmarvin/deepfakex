"""Unit tests for scripts/evaluate_calibration_metrics.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate_calibration_metrics import (  # noqa: E402
    compute_roc_auc,
    evaluate_calibration,
    infer_generator,
)


def test_compute_roc_auc_exact_with_ties_and_empty_guard() -> None:
    assert compute_roc_auc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert compute_roc_auc([0.5], [0.5]) == 0.5
    assert compute_roc_auc([0.8, 0.9], [0.1, 0.2]) == 0.0
    assert compute_roc_auc([], [0.8]) is None
    assert compute_roc_auc([0.2], []) is None


def test_infer_generator_manifest_priority_and_heuristics() -> None:
    assert (
        infer_generator("001.mp4", "001.mp4", "fake", {"generator": "FF++_Deepfakes"})
        == "FF++_Deepfakes"
    )
    assert infer_generator("DeepFakeDetection_01.mp4", "DeepFakeDetection_01.mp4", "fake") == "FF++_DeepFakeDetection"
    assert infer_generator("WhatsApp Video 2026-12-29.mp4", "WhatsApp Video 2026-12-29.mp4", "real") == "WhatsApp_Real"
    assert infer_generator("0001.mp4", "0001.mp4", "fake") == "unspecified_fake"
    assert infer_generator("0002.mp4", "0002.mp4", "real") == "unspecified_real"


def test_evaluate_calibration_metrics_end_to_end_with_per_generator_and_integrity(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    fake_val = runs_dir / "fake_45_validation.csv"
    real_val = runs_dir / "real_50_validation.csv"
    fake_manifest = runs_dir / "fake_45_manifest.csv"
    resume_log = runs_dir / "modal_infer_resume_log.csv"
    out_json = runs_dir / "calibration_metrics_report.json"

    # Saved Modal JSON for f1 (face=0.80, audio=0.75 -> calibrated fused > 0.65)
    f1_json = runs_dir / "modal_infer_fake_f1_20261230.json"
    f1_json.write_text(
        json.dumps(
            {
                "signals": [
                    {"name": "video_face", "status": "ok", "fake_probability": 0.80, "confidence": 0.85, "backend": "modal_gpu:cuda:ftcn_tt"},
                    {"name": "audio_spectrogram", "status": "ok", "fake_probability": 0.75, "confidence": 0.85, "backend": "modal_gpu:cuda:wav2vec2_xlsr_ensemble"},
                    {"name": "lip_sync", "status": "ok", "fake_probability": 0.50, "confidence": 0.15, "backend": "cpu_forensic_baseline"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Saved Modal JSON for r1 (face=0.20, audio=0.05 -> calibrated fused < 0.35)
    r1_json = runs_dir / "modal_infer_real_r1_20261230.json"
    r1_json.write_text(
        json.dumps(
            {
                "signals": [
                    {"name": "video_face", "status": "ok", "fake_probability": 0.20, "confidence": 0.85, "backend": "modal_gpu:cuda:ftcn_tt"},
                    {"name": "audio_spectrogram", "status": "ok", "fake_probability": 0.05, "confidence": 0.85, "backend": "modal_gpu:cuda:wav2vec2_xlsr_ensemble"},
                    {"name": "lip_sync", "status": "ok", "fake_probability": 0.50, "confidence": 0.15, "backend": "cpu_forensic_baseline"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Validation CSVs: 3 valid fakes (one missing from log, one failed) + 2 valid reals
    val_cols = [
        "index", "relative_path", "abs_path", "filename", "size_bytes", "sha256",
        "is_duplicate", "duplicate_of", "label", "label_source", "has_video",
        "frames_readable", "has_audio", "video_codec", "width", "height", "fps",
        "duration_sec", "audio_codec", "sample_rate", "valid_for_infer", "reason",
    ]
    with fake_val.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=val_cols)
        w.writeheader()
        for idx, (fn, sha) in enumerate([("f1.mp4", "aaa111"), ("f2.mp4", "aaa222"), ("f3_missing.mp4", "aaa333")], start=1):
            w.writerow({
                "index": idx, "relative_path": fn, "abs_path": f"/tmp/{fn}", "filename": fn,
                "size_bytes": 1000, "sha256": sha, "is_duplicate": False, "duplicate_of": "",
                "label": "fake", "label_source": "manifest", "has_video": True,
                "frames_readable": True, "has_audio": True, "video_codec": "h264",
                "width": 640, "height": 480, "fps": 30, "duration_sec": 3.0,
                "audio_codec": "aac", "sample_rate": 48000, "valid_for_infer": True, "reason": "",
            })

    with real_val.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=val_cols)
        w.writeheader()
        for idx, (fn, sha) in enumerate([("r1.mp4", "bbb111"), ("WhatsApp_r2.mp4", "bbb222")], start=1):
            w.writerow({
                "index": idx, "relative_path": fn, "abs_path": f"/tmp/{fn}", "filename": fn,
                "size_bytes": 1000, "sha256": sha, "is_duplicate": False, "duplicate_of": "",
                "label": "real", "label_source": "manifest", "has_video": True,
                "frames_readable": True, "has_audio": True, "video_codec": "h264",
                "width": 640, "height": 480, "fps": 30, "duration_sec": 3.0,
                "audio_codec": "aac", "sample_rate": 48000, "valid_for_infer": True, "reason": "",
            })

    # Manifest assigns generators to f1 and f2
    fake_manifest.write_text(
        "clip_id,filename,label,source,generator,notes\n"
        "fake45_001,f1.mp4,fake,ff-c23,FF++_Deepfakes,\n"
        "fake45_002,f2.mp4,fake,ff-c23,FF++_FaceSwap,\n",
        encoding="utf-8",
    )

    # Resume log: f1 (ok), f2 (ok, fallback fused), r1 (skipped_existing), r2 (ok), plus a failed clip
    log_cols = [
        "bucket", "index", "filename", "relative_path", "sha256", "label", "status",
        "output_json", "video_face", "audio_spectrogram", "lip_sync", "elapsed_sec", "error",
    ]
    with resume_log.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=log_cols)
        w.writeheader()
        w.writerow({
            "bucket": "fake", "index": 1, "filename": "f1.mp4", "relative_path": "f1.mp4",
            "sha256": "aaa111", "label": "fake", "status": "ok", "output_json": str(f1_json),
            "video_face": 0.80, "audio_spectrogram": 0.75, "lip_sync": 0.50, "elapsed_sec": 4.2, "error": "",
        })
        w.writerow({
            "bucket": "fake", "index": 2, "filename": "f2.mp4", "relative_path": "f2.mp4",
            "sha256": "aaa222", "label": "fake", "status": "ok", "output_json": "",
            "video_face": 0.68, "audio_spectrogram": 0.02, "lip_sync": 0.50, "elapsed_sec": 3.8, "error": "",
        })
        w.writerow({
            "bucket": "real", "index": 1, "filename": "r1.mp4", "relative_path": "r1.mp4",
            "sha256": "bbb111", "label": "real", "status": "skipped_existing", "output_json": str(r1_json),
            "video_face": 0.20, "audio_spectrogram": 0.05, "lip_sync": 0.50, "elapsed_sec": 0.0, "error": "",
        })
        w.writerow({
            "bucket": "real", "index": 2, "filename": "WhatsApp_r2.mp4", "relative_path": "WhatsApp_r2.mp4",
            "sha256": "bbb222", "label": "real", "status": "ok", "output_json": "",
            "video_face": 0.52, "audio_spectrogram": 0.01, "lip_sync": 0.50, "elapsed_sec": 4.1, "error": "",
        })
        w.writerow({
            "bucket": "fake", "index": 9, "filename": "f_err.mp4", "relative_path": "f_err.mp4",
            "sha256": "eee999", "label": "fake", "status": "failed", "output_json": "",
            "video_face": "", "audio_spectrogram": "", "lip_sync": "", "elapsed_sec": 2.0, "error": "HTTP 503",
        })

    report = evaluate_calibration(
        resume_log_csv=resume_log,
        validation_csvs=[fake_val, real_val],
        manifest_csvs=[fake_manifest],
        cutoff=0.65,
        out_json=out_json,
    )

    assert out_json.is_file()
    assert report["scored_real"] == 2
    assert report["scored_fake"] == 2
    assert report["integrity"]["valid_for_infer_total"] == 5
    assert report["integrity"]["missing_from_resume_log_count"] == 1
    assert report["integrity"]["missing_from_resume_log"] == ["f3_missing.mp4"]
    assert report["integrity"]["failed_in_resume_log"] == 1
    assert report["integrity"]["excluded_guard_violations"] == 0

    vf = report["metrics"]["video_face"]
    assert vf["roc_auc"] == 1.0
    assert vf["tpr_at_cutoff"] == 1.0
    assert vf["fpr_at_cutoff"] == 0.0
    assert vf["threshold_sweep"]["best_youden_j"]["youden_j"] == 1.0
    assert vf["threshold_sweep"]["max_tpr_at_fpr_0"]["tpr"] == 1.0
    assert len(vf["histogram"]) >= 2

    fused = report["metrics"]["fused"]
    assert fused["roc_auc"] == 1.0
    assert fused["fpr_at_cutoff"] == 0.0
    assert report["integrity"]["invalid_validation_clips"] == []

    gens = {(g["label"], g["generator"]) for g in report["per_generator"]}
    assert ("fake", "FF++_Deepfakes") in gens
    assert ("fake", "FF++_FaceSwap") in gens
    assert ("real", "WhatsApp_Real") in gens
