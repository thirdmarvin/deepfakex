"""Unit tests for scripts/validate_calibration_45.py and scripts/run_modal_infer_45.py."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_modal_infer_45 import (  # noqa: E402
    default_output_path,
    run_modal_batch,
)
from validate_calibration_45 import (  # noqa: E402
    compute_imbalance_summary,
    is_excluded_path,
    validate_calibration_batch,
)


def _make_mp4(dest: Path, with_audio: bool = True, color: str = "blue") -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg is required for calibration_45 tests"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if with_audio:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x120:d=0.6:r=15",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(dest),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x120:d=0.6:r=15",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dest),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_excluded_path_guard_blocks_huntershield_and_deepfake_eval_2024() -> None:
    assert is_excluded_path(Path("samples/calibration/batch_45/HunterShield/clip.mp4")) is True
    assert is_excluded_path(Path("samples/calibration/batch_45/DeepFake-Eval-2024/a.mp4")) is True
    assert is_excluded_path(Path("samples/calibration/batch_45/fake/deepfake_eval_2024_x.mp4")) is True
    assert is_excluded_path(Path("samples/calibration/batch_45/real/clip1.mp4")) is False


def test_validate_calibration_45_hashes_duplicates_labels_and_imbalance(tmp_path: Path) -> None:
    batch_dir = tmp_path / "batch_45"
    runs_dir = tmp_path / "runs"
    output_csv = runs_dir / "calibration_45_validation.csv"
    manifest_csv = runs_dir / "calibration_45_manifest.csv"

    # 1. Valid real clip with audio (folder label)
    real_clip = batch_dir / "real" / "r1.mp4"
    _make_mp4(real_clip, with_audio=True, color="green")

    # 2. Duplicate of real_clip -> flagged duplicate, invalid for infer
    dup_clip = batch_dir / "real" / "r1_copy.mp4"
    dup_clip.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(real_clip, dup_clip)

    # 3. Valid fake clip without audio (manifest overrides unknown folder)
    fake_clip = batch_dir / "unsorted" / "mystery_clip.mp4"
    _make_mp4(fake_clip, with_audio=False, color="red")

    # 4. Corrupt unreadable MP4
    corrupt_clip = batch_dir / "fake" / "broken.mp4"
    corrupt_clip.parent.mkdir(parents=True, exist_ok=True)
    corrupt_clip.write_bytes(b"not a real mp4 file at all")

    # 5. Excluded paths (must never appear in output CSV)
    excluded_hs = batch_dir / "HunterShield" / "hs.mp4"
    _make_mp4(excluded_hs, with_audio=True, color="yellow")
    excluded_eval = batch_dir / "DeepFake-Eval-2024" / "eval.mp4"
    _make_mp4(excluded_eval, with_audio=True, color="white")

    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv.write_text(
        "filename,label\nmystery_clip.mp4,fake\n",
        encoding="utf-8",
    )

    summary = validate_calibration_batch(
        input_dir=batch_dir,
        output_csv=output_csv,
        manifest_path=manifest_csv,
        max_clips=45,
    )

    assert output_csv.is_file()
    assert summary["excluded_guard_count"] == 2
    assert summary["total_scanned"] == 4
    assert summary["valid_for_infer"] == 2
    assert summary["duplicate_count"] == 1
    assert summary["unreadable_video_count"] == 1
    assert summary["missing_audio_valid"] == 1
    assert summary["valid_labels"] == {"real": 1, "fake": 1, "unknown": 0}
    assert summary["imbalance"]["status"] == "BALANCED"

    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = {r["filename"]: r for r in csv.DictReader(handle)}

    assert "hs.mp4" not in rows
    assert "eval.mp4" not in rows
    assert rows["r1.mp4"]["valid_for_infer"] == "True"
    assert rows["r1.mp4"]["label"] == "real"
    assert rows["r1.mp4"]["has_audio"] == "True"

    assert rows["mystery_clip.mp4"]["valid_for_infer"] == "True"
    assert rows["mystery_clip.mp4"]["label"] == "fake"
    assert rows["mystery_clip.mp4"]["label_source"] == "manifest"
    assert rows["mystery_clip.mp4"]["has_audio"] == "False"

    assert rows["r1_copy.mp4"]["is_duplicate"] == "True"
    assert rows["r1_copy.mp4"]["valid_for_infer"] == "False"
    assert rows["broken.mp4"]["frames_readable"] == "False"
    assert rows["broken.mp4"]["valid_for_infer"] == "False"


def test_compute_imbalance_summary_thresholds() -> None:
    assert compute_imbalance_summary(20, 20)["status"] == "BALANCED"
    assert compute_imbalance_summary(10, 30)["status"] == "MODERATE_IMBALANCE"
    assert compute_imbalance_summary(3, 30)["status"] == "SEVERE_IMBALANCE"
    assert compute_imbalance_summary(0, 10)["status"] == "SEVERE_IMBALANCE"
    assert compute_imbalance_summary(0, 0)["status"] == "NO_LABELED_CLIPS"


def test_run_modal_infer_45_resumes_skips_existing_and_honors_dry_run(tmp_path: Path) -> None:
    batch_dir = tmp_path / "batch_45"
    runs_dir = tmp_path / "runs"
    validation_csv = runs_dir / "calibration_45_validation.csv"

    c1 = batch_dir / "real" / "clip_one.mp4"
    c2 = batch_dir / "fake" / "clip_two.mp4"
    c3_dup = batch_dir / "real" / "clip_one_dup.mp4"
    _make_mp4(c1, with_audio=True, color="green")
    _make_mp4(c2, with_audio=True, color="red")
    shutil.copy2(c1, c3_dup)

    validate_calibration_batch(
        input_dir=batch_dir,
        output_csv=validation_csv,
        manifest_path=None,
        max_clips=45,
    )

    with validation_csv.open("r", encoding="utf-8", newline="") as handle:
        valid_rows = [r for r in csv.DictReader(handle) if r["valid_for_infer"] == "True"]
    assert len(valid_rows) == 2

    # Pre-seed valid non-empty JSON for clip_one -> must be skipped
    r1 = next(r for r in valid_rows if r["filename"] == "clip_one.mp4")
    r2 = next(r for r in valid_rows if r["filename"] == "clip_two.mp4")
    existing_json = default_output_path(runs_dir, r1["filename"], r1["sha256"])
    existing_json.write_text(
        json.dumps(
            {
                "signals": [
                    {"name": "video_face", "fake_probability": 0.31},
                    {"name": "audio_spectrogram", "fake_probability": 0.02},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Pre-seed empty (0-byte) JSON for clip_two -> must NOT be skipped
    empty_json = default_output_path(runs_dir, r2["filename"], r2["sha256"])
    empty_json.write_text("", encoding="utf-8")

    # 1. Dry-run makes zero network calls
    dry_res = run_modal_batch(
        validation_csv=validation_csv,
        outputs_dir=runs_dir,
        batch_dir=batch_dir,
        dry_run=True,
    )
    assert dry_res["skipped_existing"] == 1
    assert dry_res["dry_run_pending"] == 1
    assert dry_res["uploaded_ok"] == 0

    # 2. Live run with mocked HTTP transport uploads ONLY clip_two
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "signals": [
                    {"name": "video_face", "fake_probability": 0.72},
                    {"name": "audio_spectrogram", "fake_probability": 0.81},
                    {"name": "lip_sync", "fake_probability": 0.5},
                ]
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        res = run_modal_batch(
            validation_csv=validation_csv,
            outputs_dir=runs_dir,
            batch_dir=batch_dir,
            endpoint="https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run/infer",
            client=mock_client,
        )
    finally:
        mock_client.close()

    assert len(called_urls) == 1
    assert res["skipped_existing"] == 1
    assert res["uploaded_ok"] == 1
    assert res["failed"] == 0
    saved_r2 = json.loads(empty_json.read_text(encoding="utf-8"))
    assert saved_r2["signals"][0]["fake_probability"] == 0.72
    assert (runs_dir / "modal_infer_45_summary.csv").is_file()
