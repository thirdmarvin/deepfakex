"""Unit tests for calibration_45 seeding, validation, and resumable Modal /infer runner."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_modal_infer_45 import (  # noqa: E402
    find_existing_json,
    run_modal_batch,
)
from seed_calibration_manifests import (  # noqa: E402
    MANIFEST_COLUMNS,
    seed_bucket_manifest,
)
from validate_calibration_45 import (  # noqa: E402
    compute_imbalance_summary,
    is_excluded_path,
    main as validate_main,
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
    assert is_excluded_path(Path("samples/calibration/fake_45/HunterShield/clip.mp4")) is True
    assert is_excluded_path(Path("samples/calibration/fake_45/DeepFake-Eval-2024/a.mp4")) is True
    assert is_excluded_path(Path("samples/calibration/real_50/deepfake_eval_2024_x.mp4")) is True
    assert is_excluded_path(Path("samples/calibration/real_50/clip1.mp4")) is False


def test_seed_bucket_manifest_only_seeds_present_files_and_preserves_headers(tmp_path: Path) -> None:
    fake_dir = tmp_path / "fake_45"
    manifest_csv = tmp_path / "runs" / "fake_45_manifest.csv"

    _make_mp4(fake_dir / "1.mp4", with_audio=True, color="red")
    _make_mp4(fake_dir / "DeepFake-Eval-2024" / "excluded.mp4", with_audio=True, color="blue")

    res = seed_bucket_manifest(fake_dir, manifest_csv, bucket_label="fake", prefix="fake45")
    assert res["files_found"] == 1
    assert res["rows_total"] == 1

    with manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == MANIFEST_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["filename"] == "1.mp4"
    assert rows[0]["label"] == "fake"


def test_validate_calibration_45_hashes_duplicates_labels_and_out_csv_flag(tmp_path: Path) -> None:
    batch_dir = tmp_path / "batch_45"
    runs_dir = tmp_path / "runs"
    output_csv = runs_dir / "calibration_45_validation.csv"
    manifest_csv = runs_dir / "calibration_45_manifest.csv"

    real_clip = batch_dir / "real" / "r1.mp4"
    _make_mp4(real_clip, with_audio=True, color="green")

    dup_clip = batch_dir / "real" / "r1_copy.mp4"
    shutil.copy2(real_clip, dup_clip)

    fake_clip = batch_dir / "unsorted" / "mystery_clip.mp4"
    _make_mp4(fake_clip, with_audio=False, color="red")

    corrupt_clip = batch_dir / "fake" / "broken.mp4"
    corrupt_clip.parent.mkdir(parents=True, exist_ok=True)
    corrupt_clip.write_bytes(b"not a real mp4 file at all")

    _make_mp4(batch_dir / "HunterShield" / "hs.mp4", with_audio=True, color="yellow")
    _make_mp4(batch_dir / "DeepFake-Eval-2024" / "eval.mp4", with_audio=True, color="white")

    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv.write_text("filename,label\nmystery_clip.mp4,fake\n", encoding="utf-8")

    # Verify CLI accepts --out-csv alias
    rc = validate_main(
        [
            "--input-dir",
            str(batch_dir),
            "--manifest",
            str(manifest_csv),
            "--out-csv",
            str(output_csv),
            "--max-clips",
            "45",
        ]
    )
    assert rc == 0
    assert output_csv.is_file()

    summary = validate_calibration_batch(
        input_dir=batch_dir,
        output_csv=output_csv,
        manifest_path=manifest_csv,
        max_clips=45,
    )
    assert summary["excluded_guard_count"] == 2
    assert summary["total_scanned"] == 4
    assert summary["valid_for_infer"] == 2
    assert summary["duplicate_count"] == 1
    assert summary["unreadable_video_count"] == 1
    assert summary["missing_audio_valid"] == 1
    assert summary["valid_labels"] == {"real": 1, "fake": 1, "unknown": 0}
    assert summary["imbalance"]["status"] == "BALANCED"


def test_compute_imbalance_summary_thresholds() -> None:
    assert compute_imbalance_summary(20, 20)["status"] == "BALANCED"
    assert compute_imbalance_summary(10, 30)["status"] == "MODERATE_IMBALANCE"
    assert compute_imbalance_summary(3, 30)["status"] == "SEVERE_IMBALANCE"
    assert compute_imbalance_summary(0, 10)["status"] == "SEVERE_IMBALANCE"
    assert compute_imbalance_summary(0, 0)["status"] == "NO_LABELED_CLIPS"


def test_run_modal_infer_45_reads_both_csvs_skips_bucket_pattern_and_logs_resume(tmp_path: Path) -> None:
    fake_dir = tmp_path / "fake_45"
    real_dir = tmp_path / "real_50"
    runs_dir = tmp_path / "runs"
    fake_csv = runs_dir / "fake_45_validation.csv"
    real_csv = runs_dir / "real_50_validation.csv"
    log_csv = runs_dir / "modal_infer_resume_log.csv"

    f1 = fake_dir / "1.mp4"
    f2 = fake_dir / "2.mp4"
    r1 = real_dir / "whatsapp_real.mp4"
    _make_mp4(f1, with_audio=True, color="red")
    _make_mp4(f2, with_audio=True, color="orange")
    _make_mp4(r1, with_audio=True, color="green")

    fake_manifest = runs_dir / "fake_45_manifest.csv"
    real_manifest = runs_dir / "real_50_manifest.csv"
    seed_bucket_manifest(fake_dir, fake_manifest, "fake", "fake45")
    seed_bucket_manifest(real_dir, real_manifest, "real", "real50")

    validate_calibration_batch(fake_dir, fake_csv, manifest_path=fake_manifest, max_clips=45)
    validate_calibration_batch(real_dir, real_csv, manifest_path=real_manifest, max_clips=50)

    # Pre-seed existing timestamped JSON matching modal_infer_fake_1_*.json -> must be skipped
    preexisting_f1 = runs_dir / "modal_infer_fake_1_20261230_035853.json"
    preexisting_f1.write_text(
        json.dumps(
            {
                "signals": [
                    {"name": "video_face", "fake_probability": 0.6765},
                    {"name": "audio_spectrogram", "fake_probability": 0.0059},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert find_existing_json(runs_dir, "fake", "1.mp4") == preexisting_f1

    # Pre-seed empty (0-byte) JSON matching modal_infer_fake_2_*.json -> must NOT be skipped
    (runs_dir / "modal_infer_fake_2_20261230_035912.json").write_text("", encoding="utf-8")

    # 1. Dry-run makes zero network calls
    dry = run_modal_batch(
        validation_csvs=[fake_csv, real_csv],
        outputs_dir=runs_dir,
        log_csv=log_csv,
        dry_run=True,
    )
    assert dry["valid_rows_considered"] == 3
    assert dry["skipped_existing"] == 1
    assert dry["dry_run_pending"] == 2

    # 2. Live run with mocked HTTP transport uploads ONLY f2 and r1
    uploaded_files: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        uploaded_files.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "signals": [
                    {"name": "video_face", "fake_probability": 0.68},
                    {"name": "audio_spectrogram", "fake_probability": 0.05},
                    {"name": "lip_sync", "fake_probability": 0.5},
                ]
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        res = run_modal_batch(
            validation_csvs=[fake_csv, real_csv],
            outputs_dir=runs_dir,
            log_csv=log_csv,
            client=mock_client,
        )
    finally:
        mock_client.close()

    assert len(uploaded_files) == 2
    assert res["skipped_existing"] == 1
    assert res["uploaded_ok"] == 2
    assert res["failed"] == 0
    assert log_csv.is_file()

    with log_csv.open("r", encoding="utf-8", newline="") as handle:
        log_rows = list(csv.DictReader(handle))
    assert len(log_rows) == 3
    assert {r["bucket"] for r in log_rows} == {"fake", "real"}
    assert sum(1 for r in log_rows if r["status"] == "skipped_existing") == 1
    assert sum(1 for r in log_rows if r["status"] == "ok") == 2


def test_balanced_200_expansion_and_subfolder_collision_safety(tmp_path: Path) -> None:
    from pull_ff_c23_200 import FAKE_GENERATORS, select_balanced_expansion
    from run_modal_infer_45 import build_clip_base, find_existing_json

    remote_files: list[str] = []
    for i in range(80):
        remote_files.append(f"FaceForensics++_C23/original/{i:03d}.mp4")
    for gen in FAKE_GENERATORS:
        for i in range(30):
            remote_files.append(f"FaceForensics++_C23/{gen}/{i:03d}_{i+1:03d}.mp4")
    remote_files.append("DeepFake-Eval-2024/Deepfakes/999.mp4")

    existing_real = {f"{i:03d}.mp4" for i in range(20)}
    existing_fake = {"000_001.mp4"}
    plan = select_balanced_expansion(
        remote_files=remote_files,
        existing_real_names=existing_real,
        existing_fake_names=existing_fake,
        add_real=51,
        add_fake=56,
    )
    assert len(plan["real"]) == 51
    assert len(plan["fake"]) == 56
    assert all(Path(r).name not in existing_real for r in plan["real"])
    by_gen = {g: sum(1 for gg, _ in plan["fake"] if gg == g) for g in FAKE_GENERATORS}
    assert by_gen == {"Deepfakes": 14, "Face2Face": 14, "FaceSwap": 14, "NeuralTextures": 14}

    # Subfolder-safe skip: Deepfakes/000_003.mp4 and FaceSwap/000_003.mp4 must NOT collide
    assert build_clip_base("000_003.mp4", "FaceForensics++_C23/Deepfakes/000_003.mp4") == "Deepfakes_000_003"
    assert build_clip_base("000_003.mp4", "FaceForensics++_C23/FaceSwap/000_003.mp4") == "FaceSwap_000_003"
    assert build_clip_base("000_003.mp4", "000_003.mp4") == "000_003"

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    df_json = runs_dir / "modal_infer_fake_Deepfakes_000_003_20261230_aaa11111.json"
    df_json.write_text('{"signals": []}', encoding="utf-8")

    assert find_existing_json(runs_dir, "fake", "000_003.mp4", "aaa111112222", "FaceForensics++_C23/Deepfakes/000_003.mp4") == df_json
    assert find_existing_json(runs_dir, "fake", "000_003.mp4", "bbb999998888", "FaceForensics++_C23/FaceSwap/000_003.mp4") is None


def test_pull_ff_c23_original_fallback_and_download_staging(tmp_path: Path, monkeypatch) -> None:
    import zipfile
    import pull_ff_c23_200 as pull_mod

    # 1. When remote listing only returns fake folders (pagination truncated before `original/`),
    #    fallback generates unseen `FaceForensics++_C23/original/{i:03d}.mp4` paths.
    fake_only_remote = [
        f"FaceForensics++_C23/{gen}/{i:03d}_{i+1:03d}.mp4"
        for gen in pull_mod.FAKE_GENERATORS
        for i in range(20)
    ]
    existing_real = {f"{i:03d}.mp4" for i in range(49)}
    plan = pull_mod.select_balanced_expansion(
        remote_files=fake_only_remote,
        existing_real_names=existing_real,
        existing_fake_names=set(),
        add_real=51,
        add_fake=56,
    )
    assert len(plan["real"]) == 51
    assert plan["real_fallback_used"] is True
    assert plan["real"][0] == "FaceForensics++_C23/original/049.mp4"
    assert plan["real"][-1] == "FaceForensics++_C23/original/099.mp4"

    # 2. download_single_kaggle_file handles nested, zipped, and flat Kaggle CLI outputs cleanly
    for mode, rel in (
        ("nested", "FaceForensics++_C23/Deepfakes/002_006.mp4"),
        ("zipped", "FaceForensics++_C23/Face2Face/003_007.mp4"),
        ("flat", "FaceForensics++_C23/FaceSwap/004_008.mp4"),
    ):
        dest_root = tmp_path / mode

        def _fake_run(cmd, **_kwargs):
            stage = Path(cmd[cmd.index("-p") + 1])
            fname = Path(rel).name
            if mode == "nested":
                nested_file = stage / rel
                nested_file.parent.mkdir(parents=True, exist_ok=True)
                nested_file.write_bytes(b"fake-mp4-bytes-nested")
            elif mode == "zipped":
                zp = stage / f"{fname}.zip"
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr(fname, b"fake-mp4-bytes-zipped")
            else:
                (stage / fname).write_bytes(b"fake-mp4-bytes-flat")

            class _Proc:
                returncode = 0
                stdout = ""
                stderr = ""

            return _Proc()

        monkeypatch.setattr(pull_mod.subprocess, "run", _fake_run)
        out_path = pull_mod.download_single_kaggle_file("kaggle", "xdxd003/ff-c23", rel, dest_root)
        assert out_path == dest_root / rel
        assert out_path.is_file()
        assert out_path.stat().st_size > 0
