#!/usr/bin/env python3
"""Isolated Phase 4 (DeepFake-Eval-2024) validation, resumable inference, and locked-cutoff evaluation.

Strict isolation guarantees:
- All outputs are written ONLY under `outputs/runs/phase4/` (never touches or overwrites
  the 200-clip FF++ C23 calibration JSONs in `outputs/runs/`).
- Strictly excludes any `HunterShield` path.
- Evaluates held-out Phase 4 media at the locked `0.55` operating cutoff (with three-band
  readout `< 0.35`, `[0.35, 0.55)`, `>= 0.55`) without re-tuning on held-out data.
- `infer` requires `--confirm-modal-gpu` for live Modal GPU calls (zero accidental spend).

Usage:
    # 1. Validate held-out DeepFake-Eval-2024 clips ($0.00)
    python scripts/run_phase4_eval.py validate --dataset-dir samples/phase4/deepfake_eval_2024

    # 2. Preview resumable uploads ($0.00)
    python scripts/run_phase4_eval.py infer --dry-run

    # 3. Run live Modal GPU batch ONLY when explicitly confirmed (costs Modal credits)
    python scripts/run_phase4_eval.py infer --confirm-modal-gpu

    # 4. Evaluate held-out metrics at locked 0.55 cutoff ($0.00)
    python scripts/run_phase4_eval.py evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from deepfakex.calibration import BASE_INCONCLUSIVE_LOWER, BASE_INCONCLUSIVE_UPPER  # noqa: E402
from deepfakex.forensics import (  # noqa: E402
    FFprobeError,
    compute_sha256,
    parse_ffprobe_metadata,
    run_ffprobe,
)
from evaluate_calibration_metrics import (  # noqa: E402
    compute_fused_fallback,
    compute_fused_score_from_json,
    compute_roc_auc,
)
from run_modal_infer_45 import (  # noqa: E402
    DEFAULT_MODAL_INFER_URL,
    _extract_signal_scores,
    _write_json_atomic,
    is_valid_non_empty_json,
    post_clip_to_modal,
    sanitize_stem,
)
from validate_calibration_45 import (  # noqa: E402
    VIDEO_EXTENSIONS,
    check_frame_readable,
    compute_imbalance_summary,
    infer_label_from_path,
    normalize_label,
)

PHASE4_DEFAULT_DIR = REPO_ROOT / "outputs" / "runs" / "phase4"
PHASE4_DEFAULT_DATASET_DIR = REPO_ROOT / "samples" / "phase4" / "deepfake_eval_2024"
PHASE4_LOCKED_CUTOFF = BASE_INCONCLUSIVE_UPPER  # 0.55
PHASE4_LOWER_BAND = BASE_INCONCLUSIVE_LOWER  # 0.35

MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}

VALIDATION_COLUMNS = [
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

RESUME_LOG_COLUMNS = [
    "index",
    "filename",
    "relative_path",
    "sha256",
    "label",
    "status",
    "output_json",
    "video_face",
    "audio_spectrogram",
    "lip_sync",
    "elapsed_sec",
    "error",
]


def is_huntershield_path(path: Path) -> bool:
    """Strictly exclude any HunterShield path while allowing DeepFake-Eval-2024."""
    joined = "/".join(part.lower() for part in path.parts)
    return "huntershield" in joined


def _parse_bool(val: Any) -> bool:
    return str(val).strip().lower() in {"true", "1", "yes", "y"}


def _safe_float(val: Any) -> float | None:
    if val is None or val == "" or str(val).strip().lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def load_phase4_manifest(manifest_path: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    """Load optional Phase 4 / DeepFake-Eval-2024 CSV manifest mapping path/filename and sha256 -> label."""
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
                or lowered.get("video ground truth")
                or lowered.get("video_label")
                or lowered.get("audio ground truth")
                or lowered.get("audio_label")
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

            for col in ("relative_path", "rel_path", "path", "filepath", "file", "filename", "video_id"):
                val = lowered.get(col, "")
                if val:
                    norm = val.replace("\\", "/").lstrip("./").lower()
                    by_name[norm] = label
                    by_name[Path(norm).name.lower()] = label
                    by_name[Path(norm).stem.lower()] = label
    return by_name, by_sha


def validate_phase4_dataset(
    dataset_dir: Path,
    phase4_dir: Path = PHASE4_DEFAULT_DIR,
    manifest_path: Path | None = None,
    max_clips: int | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Scan held-out Phase 4 media and write `outputs/runs/phase4/phase4_validation.csv`."""
    phase4_dir.mkdir(parents=True, exist_ok=True)
    out_csv = phase4_dir / "phase4_validation.csv"
    by_name, by_sha = load_phase4_manifest(manifest_path)

    discovered: list[Path] = []
    huntershield_excluded = 0
    if dataset_dir.is_dir():
        candidates = sorted(
            p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
        )
        for p in candidates:
            if is_huntershield_path(p):
                huntershield_excluded += 1
                continue
            discovered.append(p)
        if max_clips is not None and max_clips > 0:
            discovered = discovered[:max_clips]

    rows: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}

    for idx, file_path in enumerate(discovered, start=1):
        rel_path = file_path.relative_to(dataset_dir)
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
        elif file_path.stem.lower() in by_name:
            label = by_name[file_path.stem.lower()]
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
                if meta.audio_streams:
                    aus = meta.audio_streams[0]
                    has_audio = True
                    audio_codec = aus.codec_name or ""
                    sample_rate = aus.sample_rate if aus.sample_rate is not None else ""
                if not has_video and not has_audio:
                    reasons.append("no_media_streams")
            except FFprobeError as exc:
                reasons.append(f"ffprobe_error: {str(exc)[:140]}")

            if has_video:
                ok_frame, frame_err = check_frame_readable(file_path, ffmpeg_bin=ffmpeg_bin)
                frames_readable = ok_frame
                if not ok_frame:
                    reasons.append(f"unreadable_frame: {frame_err}")

        if is_duplicate:
            reasons.append(f"duplicate_of:{duplicate_of}")

        valid_media = (has_video and frames_readable) or (not has_video and has_audio)
        valid_for_infer = (
            size_bytes > 0
            and not is_duplicate
            and valid_media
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

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=VALIDATION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [r for r in rows if r["valid_for_infer"]]
    real_v = sum(1 for r in valid_rows if r["label"] == "real")
    fake_v = sum(1 for r in valid_rows if r["label"] == "fake")
    unk_v = sum(1 for r in valid_rows if r["label"] == "unknown")

    return {
        "dataset_dir": str(dataset_dir),
        "dataset_exists": dataset_dir.is_dir(),
        "output_csv": str(out_csv),
        "total_scanned": len(rows),
        "huntershield_excluded": huntershield_excluded,
        "valid_for_infer": len(valid_rows),
        "duplicates": sum(1 for r in rows if r["is_duplicate"]),
        "valid_labels": {"real": real_v, "fake": fake_v, "unknown": unk_v},
        "imbalance": compute_imbalance_summary(real_v, fake_v),
    }


def phase4_clip_json_path(phase4_dir: Path, filename: str, sha256: str) -> Path:
    """Deterministic clip JSON path strictly inside `outputs/runs/phase4/clips/`."""
    clips_dir = phase4_dir / "clips"
    safe = sanitize_stem(filename, max_len=48)
    sha12 = (sha256 or "nohash")[:12]
    return clips_dir / f"phase4_{safe}_{sha12}.json"


def run_phase4_infer(
    phase4_dir: Path = PHASE4_DEFAULT_DIR,
    endpoint: str = DEFAULT_MODAL_INFER_URL,
    timeout_sec: float = 240.0,
    retries: int = 2,
    limit: int | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
    confirm_modal_gpu: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Resumable Phase 4 inference runner writing strictly to `outputs/runs/phase4/`."""
    val_csv = phase4_dir / "phase4_validation.csv"
    if not val_csv.is_file():
        raise FileNotFoundError(
            f"Phase 4 validation CSV not found: {val_csv}. Run `python scripts/run_phase4_eval.py validate` first."
        )

    if not dry_run and client is None and not confirm_modal_gpu:
        raise RuntimeError(
            "COST GUARD: Live Modal GPU inference uses Modal credits. "
            "Run with `--dry-run` first ($0.00), or pass `--confirm-modal-gpu` when you intentionally "
            "want to run Modal GPU (and run `modal app stop deepfakex-gpu-worker` immediately after)."
        )

    with val_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        valid_rows = [r for r in csv.DictReader(handle) if _parse_bool(r.get("valid_for_infer"))]
    if limit is not None and limit >= 0:
        valid_rows = valid_rows[:limit]

    clips_dir = phase4_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    log_csv = phase4_dir / "phase4_resume_log.csv"
    log_rows: list[dict[str, Any]] = []

    skipped = 0
    uploaded = 0
    failed = 0
    dry_pending = 0

    owns_client = client is None and not dry_run
    active_client = client
    if owns_client:
        active_client = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=timeout_sec, write=120.0, pool=30.0)
        )

    try:
        for row in valid_rows:
            idx = row.get("index", "")
            filename = row.get("filename", "")
            rel_path = row.get("relative_path", "")
            sha256 = row.get("sha256", "")
            label = row.get("label", "unknown")
            target_json = phase4_clip_json_path(phase4_dir, filename, sha256)

            if not overwrite and is_valid_non_empty_json(target_json):
                skipped += 1
                payload = json.loads(target_json.read_text(encoding="utf-8"))
                vf, au, ls = _extract_signal_scores(payload)
                print(f"[SKIP] {rel_path} -> {target_json.name} (face={vf}, audio={au})")
                log_rows.append(
                    {
                        "index": idx,
                        "filename": filename,
                        "relative_path": rel_path,
                        "sha256": sha256,
                        "label": label,
                        "status": "skipped_existing",
                        "output_json": str(target_json),
                        "video_face": vf,
                        "audio_spectrogram": au,
                        "lip_sync": ls,
                        "elapsed_sec": 0.0,
                        "error": "",
                    }
                )
                continue

            clip_path = Path(row.get("abs_path") or "")
            if dry_run:
                dry_pending += 1
                print(f"[DRY-RUN] would upload {rel_path} (exists={clip_path.is_file()}) -> {target_json.name}")
                continue

            if not clip_path.is_file():
                failed += 1
                err_msg = f"Missing file: {clip_path}"
                print(f"[FAIL] {rel_path} -> {err_msg}")
                log_rows.append(
                    {
                        "index": idx,
                        "filename": filename,
                        "relative_path": rel_path,
                        "sha256": sha256,
                        "label": label,
                        "status": "failed",
                        "output_json": "",
                        "video_face": "",
                        "audio_spectrogram": "",
                        "lip_sync": "",
                        "elapsed_sec": 0.0,
                        "error": err_msg,
                    }
                )
                continue

            t0 = time.perf_counter()
            try:
                assert active_client is not None
                payload = post_clip_to_modal(active_client, endpoint, clip_path, retries=retries)
                elapsed = round(time.perf_counter() - t0, 2)
                _write_json_atomic(target_json, payload)
                vf, au, ls = _extract_signal_scores(payload)
                uploaded += 1
                print(f"[OK]   {rel_path} ({elapsed:.2f}s) -> {target_json.name} (face={vf}, audio={au})")
                log_rows.append(
                    {
                        "index": idx,
                        "filename": filename,
                        "relative_path": rel_path,
                        "sha256": sha256,
                        "label": label,
                        "status": "ok",
                        "output_json": str(target_json),
                        "video_face": vf,
                        "audio_spectrogram": au,
                        "lip_sync": ls,
                        "elapsed_sec": elapsed,
                        "error": "",
                    }
                )
            except Exception as exc:
                elapsed = round(time.perf_counter() - t0, 2)
                failed += 1
                print(f"[FAIL] {rel_path} ({elapsed:.2f}s) -> {exc}")
                log_rows.append(
                    {
                        "index": idx,
                        "filename": filename,
                        "relative_path": rel_path,
                        "sha256": sha256,
                        "label": label,
                        "status": "failed",
                        "output_json": "",
                        "video_face": "",
                        "audio_spectrogram": "",
                        "lip_sync": "",
                        "elapsed_sec": elapsed,
                        "error": str(exc),
                    }
                )
    finally:
        if owns_client and active_client is not None:
            active_client.close()

    if not dry_run:
        with log_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESUME_LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(log_rows)

    if uploaded > 0:
        print("\n[COST REMINDER] Run `modal app stop deepfakex-gpu-worker` now so idle containers cost $0.00.")

    return {
        "phase4_dir": str(phase4_dir),
        "log_csv": str(log_csv),
        "considered": len(valid_rows),
        "skipped_existing": skipped,
        "uploaded_ok": uploaded,
        "failed": failed,
        "dry_run_pending": dry_pending,
        "dry_run": dry_run,
    }


def _compute_locked_metrics(
    records: list[dict[str, Any]],
    score_key: str,
    cutoff: float = PHASE4_LOCKED_CUTOFF,
    lower_band: float = PHASE4_LOWER_BAND,
) -> dict[str, Any]:
    real_vals = [float(r[score_key]) for r in records if r["label"] == "real" and r.get(score_key) is not None]
    fake_vals = [float(r[score_key]) for r in records if r["label"] == "fake" and r.get(score_key) is not None]

    tp = sum(1 for x in fake_vals if x >= cutoff)
    fp = sum(1 for x in real_vals if x >= cutoff)
    tpr = round(tp / len(fake_vals), 4) if fake_vals else None
    fpr = round(fp / len(real_vals), 4) if real_vals else None
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    f1 = round((2.0 * prec * tpr / (prec + tpr)), 4) if (prec is not None and tpr is not None and (prec + tpr) > 0) else None
    bal_acc = round(0.5 * (tpr + (1.0 - fpr)), 4) if (tpr is not None and fpr is not None) else None

    def _bands(vals: list[float]) -> dict[str, int]:
        return {
            "likely_real_lt_035": sum(1 for x in vals if x < lower_band),
            "review_band_035_to_cutoff": sum(1 for x in vals if lower_band <= x < cutoff),
            "likely_fake_ge_cutoff": sum(1 for x in vals if x >= cutoff),
        }

    return {
        "locked_cutoff": cutoff,
        "n_real": len(real_vals),
        "n_fake": len(fake_vals),
        "roc_auc": compute_roc_auc(real_vals, fake_vals),
        "tpr_at_cutoff": tpr,
        "fpr_at_cutoff": fpr,
        "f1_at_cutoff": f1,
        "balanced_accuracy": bal_acc,
        "real_mean": round(statistics.mean(real_vals), 4) if real_vals else None,
        "fake_mean": round(statistics.mean(fake_vals), 4) if fake_vals else None,
        "real_three_band": _bands(real_vals),
        "fake_three_band": _bands(fake_vals),
    }


def evaluate_phase4(
    phase4_dir: Path = PHASE4_DEFAULT_DIR,
    locked_cutoff: float = PHASE4_LOCKED_CUTOFF,
) -> dict[str, Any]:
    """Evaluate Phase 4 held-out results at the locked 0.55 operating cutoff."""
    log_csv = phase4_dir / "phase4_resume_log.csv"
    if not log_csv.is_file():
        raise FileNotFoundError(f"Phase 4 resume log not found: {log_csv}")

    records: list[dict[str, Any]] = []
    failed_count = 0
    quality_floor_count = 0

    with log_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            status = (row.get("status") or "").strip().lower()
            if status not in {"ok", "skipped_existing"}:
                failed_count += 1
                continue
            label = normalize_label(row.get("label"))
            vf = _safe_float(row.get("video_face"))
            au = _safe_float(row.get("audio_spectrogram"))
            ls = _safe_float(row.get("lip_sync"))
            out_json_raw = (row.get("output_json") or "").strip()
            out_json_path = Path(out_json_raw) if out_json_raw else None

            fused, verdict_label = compute_fused_score_from_json(out_json_path)
            if fused is None:
                fused = compute_fused_fallback(vf, au, ls)
            if out_json_path and out_json_path.is_file():
                try:
                    raw_text = out_json_path.read_text(encoding="utf-8")
                    if "INCONCLUSIVE_QUALITY_FLOOR" in raw_text:
                        quality_floor_count += 1
                except Exception:
                    pass

            records.append(
                {
                    "filename": row.get("filename", ""),
                    "relative_path": row.get("relative_path", ""),
                    "label": label,
                    "video_face": vf,
                    "audio_spectrogram": au,
                    "lip_sync": ls,
                    "fused": fused,
                    "verdict_label": verdict_label,
                }
            )

    metrics = {
        "video_face": _compute_locked_metrics(records, "video_face", cutoff=locked_cutoff),
        "audio_spectrogram": _compute_locked_metrics(records, "audio_spectrogram", cutoff=locked_cutoff),
        "fused": _compute_locked_metrics(records, "fused", cutoff=locked_cutoff),
    }

    report = {
        "phase": 4,
        "dataset": "DeepFake-Eval-2024 (held-out)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_operating_cutoff": locked_cutoff,
        "review_band": [PHASE4_LOWER_BAND, locked_cutoff],
        "scored_total": len(records),
        "scored_real": sum(1 for r in records if r["label"] == "real"),
        "scored_fake": sum(1 for r in records if r["label"] == "fake"),
        "failed_count": failed_count,
        "quality_floor_count": quality_floor_count,
        "metrics": metrics,
    }

    out_json = phase4_dir / "phase4_eval_report.json"
    out_md = phase4_dir / "phase4_eval_summary.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _fmt(v: Any) -> str:
        return "n/a" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)

    md_lines = [
        "# DeepfakeX Phase 4 Held-Out Evaluation (`DeepFake-Eval-2024`)",
        "",
        f"- **Locked Operating Cutoff:** `{locked_cutoff:.2f}` (Review band: `[{PHASE4_LOWER_BAND:.2f}, {locked_cutoff:.2f})`)",
        f"- **Scored Clips:** `{report['scored_total']}` (`real={report['scored_real']}`, `fake={report['scored_fake']}`, `failed={failed_count}`)",
        "",
        "| Modality | n_real | n_fake | ROC-AUC | TPR@0.55 | FPR@0.55 | F1@0.55 | BalAcc | Real Mean | Fake Mean |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mod in ("video_face", "audio_spectrogram", "fused"):
        m = metrics[mod]
        md_lines.append(
            f"| {mod} | {m['n_real']} | {m['n_fake']} | {_fmt(m['roc_auc'])} | "
            f"{_fmt(m['tpr_at_cutoff'])} | {_fmt(m['fpr_at_cutoff'])} | {_fmt(m['f1_at_cutoff'])} | "
            f"{_fmt(m['balanced_accuracy'])} | {_fmt(m['real_mean'])} | {_fmt(m['fake_mean'])} |"
        )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Phase 4 (DeepFake-Eval-2024) evaluation pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate held-out DeepFake-Eval-2024 clips ($0.00).")
    p_val.add_argument("--dataset-dir", type=Path, default=PHASE4_DEFAULT_DATASET_DIR)
    p_val.add_argument("--manifest", type=Path, default=None)
    p_val.add_argument("--phase4-dir", type=Path, default=PHASE4_DEFAULT_DIR)
    p_val.add_argument("--max-clips", type=int, default=None)

    p_inf = sub.add_parser("infer", help="Resumable Phase 4 inference runner (requires --confirm-modal-gpu for live calls).")
    p_inf.add_argument("--phase4-dir", type=Path, default=PHASE4_DEFAULT_DIR)
    p_inf.add_argument("--endpoint", type=str, default=DEFAULT_MODAL_INFER_URL)
    p_inf.add_argument("--timeout", type=float, default=240.0)
    p_inf.add_argument("--retries", type=int, default=2)
    p_inf.add_argument("--limit", type=int, default=None)
    p_inf.add_argument("--dry-run", action="store_true")
    p_inf.add_argument("--overwrite", action="store_true")
    p_inf.add_argument("--confirm-modal-gpu", action="store_true")

    p_ev = sub.add_parser("evaluate", help="Evaluate Phase 4 metrics at locked 0.55 operating cutoff ($0.00).")
    p_ev.add_argument("--phase4-dir", type=Path, default=PHASE4_DEFAULT_DIR)
    p_ev.add_argument("--cutoff", type=float, default=PHASE4_LOCKED_CUTOFF)

    args = parser.parse_args(argv)

    if args.command == "validate":
        summary = validate_phase4_dataset(
            dataset_dir=args.dataset_dir,
            phase4_dir=args.phase4_dir,
            manifest_path=args.manifest,
            max_clips=args.max_clips,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "infer":
        res = run_phase4_infer(
            phase4_dir=args.phase4_dir,
            endpoint=args.endpoint,
            timeout_sec=args.timeout,
            retries=args.retries,
            limit=args.limit,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            confirm_modal_gpu=args.confirm_modal_gpu,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["failed"] == 0 else 1

    report = evaluate_phase4(phase4_dir=args.phase4_dir, locked_cutoff=args.cutoff)
    print((args.phase4_dir / "phase4_eval_summary.md").read_text(encoding="utf-8"))
    print(f"Saved JSON report to: {args.phase4_dir / 'phase4_eval_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
