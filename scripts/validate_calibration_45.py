#!/usr/bin/env python3
"""Validate up to 45 calibration video clips before running Modal GPU inference.

Scans `samples/calibration/batch_45` (strictly excluding HunterShield and
DeepFake-Eval-2024 paths), computes SHA-256 hashes, flags duplicates, verifies
readable video frames and audio tracks via FFmpeg/FFprobe, infers real/fake
labels from `outputs/runs/calibration_45_manifest.csv` or folder names, and
writes `outputs/runs/calibration_45_validation.csv`.

Usage:
    python scripts/validate_calibration_45.py
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepfakex.forensics import (  # noqa: E402
    FFprobeError,
    compute_sha256,
    parse_ffprobe_metadata,
    run_ffprobe,
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".flv"}
EXCLUDED_TOKENS = ("huntershield", "deepfake-eval-2024", "deepfake_eval_2024", "deepfakeeval2024")

CSV_COLUMNS = [
    "index",
    "relative_path",
    "abs_path",
    "filename",
    "size_bytes",
    "sha256",
    "is_duplicate",
    "duplicate_of",
    "label",
    "label_source",
    "has_video",
    "frames_readable",
    "has_audio",
    "video_codec",
    "width",
    "height",
    "fps",
    "duration_sec",
    "audio_codec",
    "sample_rate",
    "valid_for_infer",
    "reason",
]


def is_excluded_path(path: Path) -> bool:
    """Return True if any path segment matches HunterShield or DeepFake-Eval-2024."""
    joined = "/".join(part.lower() for part in path.parts)
    return any(token in joined for token in EXCLUDED_TOKENS)


def normalize_label(raw: Any) -> str:
    """Normalize diverse manifest/folder label values to 'real', 'fake', or 'unknown'."""
    if raw is None:
        return "unknown"
    val = str(raw).strip().lower()
    if val in {"real", "bonafide", "bona_fide", "authentic", "genuine", "original", "0", "false"}:
        return "real"
    if val in {"fake", "deepfake", "spoof", "synthetic", "manipulated", "ai", "generated", "1", "true"}:
        return "fake"
    return "unknown"


def load_manifest_labels(manifest_path: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    """Load optional CSV manifest mapping relative_path/filename and sha256 -> normalized label."""
    by_name: dict[str, str] = {}
    by_sha: dict[str, str] = {}
    if manifest_path is None or not manifest_path.is_file():
        return by_name, by_sha

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return by_name, by_sha
        for row in reader:
            lowered = {k.strip().lower(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k}
            raw_label = (
                lowered.get("label")
                or lowered.get("ground_truth")
                or lowered.get("truth")
                or lowered.get("class")
                or lowered.get("is_fake")
            )
            label = normalize_label(raw_label)
            if label == "unknown":
                continue

            sha = lowered.get("sha256", "").lower()
            if sha:
                by_sha[sha] = label

            for key_col in ("relative_path", "rel_path", "path", "filepath", "file", "filename"):
                key_val = lowered.get(key_col, "")
                if key_val:
                    norm = key_val.replace("\\", "/").lstrip("./").lower()
                    by_name[norm] = label
                    by_name[Path(norm).name.lower()] = label
    return by_name, by_sha


def infer_label_from_path(rel_path: Path) -> str:
    """Infer 'real' or 'fake' from folder names (or clear filename prefixes)."""
    # Check directory segments first (closest parent takes precedence)
    for part in reversed(rel_path.parent.parts):
        tok = part.strip().lower()
        if not tok:
            continue
        if tok in {"real", "reals", "bonafide", "authentic", "genuine"} or tok.startswith("real_") or tok.startswith("real-") or tok.endswith("_real") or tok.endswith("-real"):
            return "real"
        if tok in {"fake", "fakes", "deepfake", "deepfakes", "spoof", "synthetic", "manipulated"} or tok.startswith("fake_") or tok.startswith("fake-") or tok.endswith("_fake") or tok.endswith("-fake"):
            return "fake"

    # Fallback: explicit filename prefix
    stem = rel_path.stem.lower()
    if stem.startswith(("real_", "real-", "bonafide_")):
        return "real"
    if stem.startswith(("fake_", "fake-", "deepfake_", "spoof_")):
        return "fake"
    return "unknown"


def check_frame_readable(
    file_path: Path,
    ffmpeg_bin: str | None = None,
    timeout_sec: int = 20,
) -> tuple[bool, str]:
    """Decode at least one video frame via FFmpeg (or OpenCV fallback) to verify readability."""
    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if resolved_ffmpeg:
        cmd = [
            resolved_ffmpeg,
            "-v",
            "error",
            "-i",
            str(file_path),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"ffmpeg frame decode timed out after {timeout_sec}s"
        except OSError as exc:
            return False, f"ffmpeg launch error: {exc}"
        if proc.returncode == 0:
            return True, ""
        detail = (proc.stderr or proc.stdout or "ffmpeg decode failed").strip().splitlines()
        return False, detail[0][:200] if detail else "ffmpeg decode failed"

    # Optional OpenCV fallback when ffmpeg is absent
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(file_path))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None and frame.size > 0:
            return True, ""
        return False, "OpenCV could not read a video frame"
    except Exception as exc:
        return False, f"No ffmpeg or OpenCV available for frame check ({exc})"


def compute_imbalance_summary(real_count: int, fake_count: int) -> dict[str, Any]:
    """Evaluate class balance among labeled valid clips."""
    labeled = real_count + fake_count
    if labeled == 0:
        return {
            "labeled_total": 0,
            "real_pct": 0.0,
            "fake_pct": 0.0,
            "ratio_str": "0:0",
            "status": "NO_LABELED_CLIPS",
            "note": "No labeled real/fake clips found. Add labels in calibration_45_manifest.csv or real/ and fake/ subfolders.",
        }

    real_pct = round(100.0 * real_count / labeled, 1)
    fake_pct = round(100.0 * fake_count / labeled, 1)
    minority_pct = min(real_pct, fake_pct)

    if real_count == 0 or fake_count == 0:
        status = "SEVERE_IMBALANCE"
        note = "One class has 0 valid clips — add both real and fake videos before threshold tuning."
    elif minority_pct < 20.0:
        status = "SEVERE_IMBALANCE"
        note = f"Minority class is {minority_pct:.1f}% (<20%); ROC/FPR estimates will have high variance."
    elif minority_pct < 35.0:
        status = "MODERATE_IMBALANCE"
        note = f"Minority class is {minority_pct:.1f}% (35%-65% target); usable, but watch per-class FPR/TPR."
    else:
        status = "BALANCED"
        note = f"Healthy class split ({real_pct:.1f}% real / {fake_pct:.1f}% fake)."

    return {
        "labeled_total": labeled,
        "real_pct": real_pct,
        "fake_pct": fake_pct,
        "ratio_str": f"{real_count}:{fake_count}",
        "status": status,
        "note": note,
    }


def validate_calibration_batch(
    input_dir: Path,
    output_csv: Path,
    manifest_path: Path | None = None,
    max_clips: int = 45,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Scan up to `max_clips` video files, validate media & labels, and write CSV."""
    by_name, by_sha = load_manifest_labels(manifest_path)

    discovered: list[Path] = []
    excluded_guard_count = 0
    truncated_count = 0

    if input_dir.is_dir():
        all_candidates = sorted(
            p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        filtered: list[Path] = []
        for path in all_candidates:
            if is_excluded_path(path):
                excluded_guard_count += 1
                continue
            filtered.append(path)
        if len(filtered) > max_clips:
            truncated_count = len(filtered) - max_clips
        discovered = filtered[:max_clips]

    rows: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}

    for idx, file_path in enumerate(discovered, start=1):
        rel_path = file_path.relative_to(input_dir)
        rel_posix = rel_path.as_posix()
        size_bytes = file_path.stat().st_size

        sha256 = compute_sha256(file_path) if size_bytes > 0 else ""
        is_duplicate = False
        duplicate_of = ""
        if sha256:
            if sha256 in seen_hashes:
                is_duplicate = True
                duplicate_of = seen_hashes[sha256]
            else:
                seen_hashes[sha256] = rel_posix

        # Label resolution: manifest (by sha256 -> rel_path -> filename) > folder/filename inference
        label = "unknown"
        label_source = "unknown"
        if sha256 and sha256 in by_sha:
            label = by_sha[sha256]
            label_source = "manifest"
        elif rel_posix.lower() in by_name:
            label = by_name[rel_posix.lower()]
            label_source = "manifest"
        elif file_path.name.lower() in by_name:
            label = by_name[file_path.name.lower()]
            label_source = "manifest"
        else:
            inferred = infer_label_from_path(rel_path)
            if inferred != "unknown":
                label = inferred
                label_source = "folder"

        has_video = False
        frames_readable = False
        has_audio = False
        video_codec = ""
        width: int | str = ""
        height: int | str = ""
        fps: float | str = ""
        duration_sec: float | str = ""
        audio_codec = ""
        sample_rate: int | str = ""
        reasons: list[str] = []

        if size_bytes == 0:
            reasons.append("empty_file")
        else:
            try:
                raw_probe = run_ffprobe(file_path, ffprobe_bin=ffprobe_bin, timeout_sec=20)
                meta = parse_ffprobe_metadata(raw_probe, include_raw=False)
                duration_sec = round(meta.duration_sec, 3) if meta.duration_sec is not None else ""
                if meta.video_streams:
                    vs = meta.video_streams[0]
                    has_video = True
                    video_codec = vs.codec_name or ""
                    width = vs.width if vs.width is not None else ""
                    height = vs.height if vs.height is not None else ""
                    fps = vs.fps if vs.fps is not None else ""
                else:
                    reasons.append("no_video_stream")

                if meta.audio_streams:
                    aus = meta.audio_streams[0]
                    has_audio = True
                    audio_codec = aus.codec_name or ""
                    sample_rate = aus.sample_rate if aus.sample_rate is not None else ""
                else:
                    reasons.append("no_audio_track")
            except FFprobeError as exc:
                reasons.append(f"ffprobe_error: {str(exc)[:140]}")

            if has_video:
                ok_frame, frame_err = check_frame_readable(file_path, ffmpeg_bin=ffmpeg_bin)
                frames_readable = ok_frame
                if not ok_frame:
                    reasons.append(f"unreadable_frame: {frame_err}")

        if is_duplicate:
            reasons.append(f"duplicate_of:{duplicate_of}")

        valid_for_infer = (
            size_bytes > 0
            and not is_duplicate
            and has_video
            and frames_readable
            and not any(r.startswith("ffprobe_error") for r in reasons)
        )

        rows.append(
            {
                "index": idx,
                "relative_path": rel_posix,
                "abs_path": str(file_path.resolve()),
                "filename": file_path.name,
                "size_bytes": size_bytes,
                "sha256": sha256,
                "is_duplicate": is_duplicate,
                "duplicate_of": duplicate_of,
                "label": label,
                "label_source": label_source,
                "has_video": has_video,
                "frames_readable": frames_readable,
                "has_audio": has_audio,
                "video_codec": video_codec,
                "width": width,
                "height": height,
                "fps": fps,
                "duration_sec": duration_sec,
                "audio_codec": audio_codec,
                "sample_rate": sample_rate,
                "valid_for_infer": valid_for_infer,
                "reason": "; ".join(reasons),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [r for r in rows if r["valid_for_infer"]]
    real_valid = sum(1 for r in valid_rows if r["label"] == "real")
    fake_valid = sum(1 for r in valid_rows if r["label"] == "fake")
    unknown_valid = sum(1 for r in valid_rows if r["label"] == "unknown")

    summary = {
        "input_dir": str(input_dir),
        "input_dir_exists": input_dir.is_dir(),
        "manifest_path": str(manifest_path) if manifest_path else "",
        "manifest_found": bool(manifest_path and manifest_path.is_file()),
        "output_csv": str(output_csv),
        "max_clips": max_clips,
        "total_scanned": len(rows),
        "excluded_guard_count": excluded_guard_count,
        "truncated_beyond_max": truncated_count,
        "valid_for_infer": len(valid_rows),
        "invalid_count": len(rows) - len(valid_rows),
        "duplicate_count": sum(1 for r in rows if r["is_duplicate"]),
        "unreadable_video_count": sum(1 for r in rows if not r["frames_readable"]),
        "missing_audio_total": sum(1 for r in rows if not r["has_audio"]),
        "missing_audio_valid": sum(1 for r in valid_rows if not r["has_audio"]),
        "valid_labels": {
            "real": real_valid,
            "fake": fake_valid,
            "unknown": unknown_valid,
        },
        "imbalance": compute_imbalance_summary(real_valid, fake_valid),
    }
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    """Print human-readable validation counts and class-imbalance check."""
    print("=== Calibration Batch-45 Validation Summary ===")
    print(f"Input dir            : {summary['input_dir']} (exists={summary['input_dir_exists']})")
    print(f"Manifest CSV         : {summary['manifest_path']} (found={summary['manifest_found']})")
    print(f"Validation CSV       : {summary['output_csv']}")
    print(f"Scanned clips        : {summary['total_scanned']} (cap={summary['max_clips']}, truncated={summary['truncated_beyond_max']})")
    print(f"Excluded by guard    : {summary['excluded_guard_count']} (HunterShield / DeepFake-Eval-2024)")
    print(f"Valid for infer      : {summary['valid_for_infer']}")
    print(f"Invalid clips        : {summary['invalid_count']} (duplicates={summary['duplicate_count']}, unreadable_video={summary['unreadable_video_count']})")
    print(f"Missing audio track  : {summary['missing_audio_valid']} of {summary['valid_for_infer']} valid clips ({summary['missing_audio_total']} total)")

    labels = summary["valid_labels"]
    print(f"Valid label counts   : real={labels['real']}, fake={labels['fake']}, unknown={labels['unknown']}")

    imb = summary["imbalance"]
    print(
        f"Imbalance check      : {imb['status']} "
        f"(real:fake = {imb['ratio_str']} | {imb['real_pct']}% / {imb['fake_pct']}%)"
    )
    print(f"Imbalance note       : {imb['note']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate up to 45 calibration clips before Modal GPU inference.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration" / "batch_45",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs" / "calibration_45_manifest.csv",
    )
    parser.add_argument(
        "--out-csv",
        "--output-csv",
        dest="output_csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs" / "calibration_45_validation.csv",
    )
    parser.add_argument("--max-clips", type=int, default=45)
    args = parser.parse_args(argv)

    summary = validate_calibration_batch(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        manifest_path=args.manifest,
        max_clips=args.max_clips,
    )
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
