#!/usr/bin/env python3
"""Resumable Modal GPU /infer batch runner for fake_45 and real_50 validation CSVs.

Reads `valid_for_infer=True` rows from both `outputs/runs/fake_45_validation.csv`
and `outputs/runs/real_50_validation.csv` (configurable via `--validation-csvs`),
skips clips that already have a valid non-empty JSON in `outputs/runs/` matching
`modal_infer_<bucket>_<base>_*.json`, logs results to
`outputs/runs/modal_infer_resume_log.csv`, and posts remaining clips to
`https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run/infer`.

Usage:
    # Preview what would be skipped vs uploaded (zero network calls)
    python scripts/run_modal_infer_45.py --dry-run

    # Smoke-test 2 clips first
    python scripts/run_modal_infer_45.py --limit 2

    # Run full resumable batch across both buckets
    python scripts/run_modal_infer_45.py
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODAL_INFER_URL = "https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run/infer"
DEFAULT_VALIDATION_CSVS = [
    REPO_ROOT / "outputs" / "runs" / "fake_45_validation.csv",
    REPO_ROOT / "outputs" / "runs" / "real_50_validation.csv",
]

RESUME_LOG_COLUMNS = [
    "bucket",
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


def _parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def sanitize_stem(name: str, max_len: int = 48) -> str:
    """Create a filesystem-safe stem for JSON output filenames."""
    stem = Path(name).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return (cleaned or "clip")[:max_len]


def infer_bucket_name(validation_csv: Path, row_label: str = "") -> str:
    """Infer bucket tag ('fake', 'real', etc.) from validation CSV name or row label."""
    stem = validation_csv.stem.lower()
    if stem.startswith("fake"):
        return "fake"
    if stem.startswith("real"):
        return "real"
    lbl = row_label.strip().lower()
    if lbl in {"fake", "real"}:
        return lbl
    cleaned = re.sub(r"_validation$", "", stem)
    return sanitize_stem(cleaned, max_len=24) or "batch"


def build_clip_base(filename: str, relative_path: str = "") -> str:
    """Return collision-free base name: top-level keeps stem; subfolder clips prefix parent generator."""
    rel = Path(relative_path.replace("\\", "/")) if relative_path else Path(filename)
    parent = rel.parent.name.strip()
    stem = Path(filename).stem
    if parent and parent not in {".", ""}:
        return sanitize_stem(f"{parent}_{stem}", max_len=64)
    return sanitize_stem(stem, max_len=48)


def default_output_path(
    outputs_dir: Path,
    bucket: str,
    filename: str,
    sha256: str = "",
    timestamp: str | None = None,
    relative_path: str = "",
) -> Path:
    """Output path matching `modal_infer_<bucket>_<base>_*.json` inside outputs/runs/."""
    base = build_clip_base(filename, relative_path=relative_path)
    suffix = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if sha256:
        suffix = f"{suffix}_{sha256[:8]}"
    return outputs_dir / f"modal_infer_{bucket}_{base}_{suffix}.json"


def is_valid_non_empty_json(path: Path) -> bool:
    """Return True if `path` exists, is non-empty, and parses as a non-empty JSON dict."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and bool(data)
    except Exception:
        return False


def find_existing_json(
    outputs_dir: Path,
    bucket: str,
    filename: str,
    sha256: str = "",
    relative_path: str = "",
) -> Path | None:
    """Return existing non-empty JSON matching `modal_infer_<bucket>_<base>_*.json` (subfolder-safe)."""
    if not outputs_dir.is_dir():
        return None

    rel = Path(relative_path.replace("\\", "/")) if relative_path else Path(filename)
    has_subfolder = bool(rel.parent.name.strip() and rel.parent.name.strip() != ".")

    patterns: list[str] = []
    if has_subfolder:
        sub_base = build_clip_base(filename, relative_path=relative_path)
        patterns.append(f"modal_infer_{bucket}_{sub_base}_*.json")
    else:
        raw_base = Path(filename).stem
        safe_base = sanitize_stem(filename)
        patterns.append(f"modal_infer_{bucket}_{raw_base}_*.json")
        if safe_base != raw_base:
            patterns.append(f"modal_infer_{bucket}_{safe_base}_*.json")

    if sha256 and len(sha256) >= 8:
        patterns.append(f"modal_infer_{bucket}_*{sha256[:8]}*.json")

    for pattern in patterns:
        for candidate in sorted(outputs_dir.glob(pattern)):
            if is_valid_non_empty_json(candidate):
                return candidate
    return None


def resolve_clip_path(row: dict[str, str], batch_dir: Path | None = None) -> Path:
    """Resolve clip path from validation CSV row (`abs_path` or `batch_dir / relative_path`)."""
    abs_raw = (row.get("abs_path") or "").strip()
    if abs_raw:
        p = Path(abs_raw)
        if p.is_file():
            return p
    rel_raw = (row.get("relative_path") or "").strip()
    if rel_raw and batch_dir is not None:
        p = batch_dir / rel_raw
        if p.is_file():
            return p
    return Path(abs_raw or rel_raw)


def _extract_signal_scores(payload: dict[str, Any]) -> tuple[Any, Any, Any]:
    sigs = {s.get("name"): s for s in (payload.get("signals") or []) if isinstance(s, dict)}
    vf = (sigs.get("video_face") or {}).get("fake_probability")
    au = (sigs.get("audio_spectrogram") or {}).get("fake_probability")
    ls = (sigs.get("lip_sync") or {}).get("fake_probability")
    return vf, au, ls


def _write_json_atomic(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, target)


def _write_resume_log(log_csv: Path, rows: list[dict[str, Any]]) -> None:
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = log_csv.with_suffix(log_csv.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESUME_LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, log_csv)


def post_clip_to_modal(
    client: httpx.Client,
    endpoint: str,
    clip_path: Path,
    retries: int = 2,
    retry_delay_sec: float = 3.0,
) -> dict[str, Any]:
    """Upload a single clip to Modal /infer with retries on transient HTTP/network failures."""
    mime_type = mimetypes.guess_type(clip_path.name)[0] or "application/octet-stream"
    last_error: Exception | None = None

    for attempt in range(1, retries + 2):
        try:
            with clip_path.open("rb") as handle:
                files = {"file": (clip_path.name, handle, mime_type)}
                resp = client.post(endpoint, files=files)
            if resp.status_code == 200:
                payload = resp.json()
                if not isinstance(payload, dict) or not payload:
                    raise RuntimeError("Modal /infer returned empty or non-object JSON payload.")
                return payload
            snippet = resp.text[:240].replace("\n", " ")
            raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")
        except Exception as exc:
            last_error = exc
            if attempt <= retries:
                time.sleep(retry_delay_sec * attempt)
                continue
            break

    raise RuntimeError(f"Failed after {retries + 1} attempt(s): {last_error}")


def run_modal_batch(
    validation_csvs: list[Path] | Path,
    outputs_dir: Path,
    log_csv: Path | None = None,
    endpoint: str = DEFAULT_MODAL_INFER_URL,
    timeout_sec: float = 240.0,
    retries: int = 2,
    limit: int | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run resumable Modal /infer uploads across one or more validation CSVs."""
    csv_list = [validation_csvs] if isinstance(validation_csvs, Path) else list(validation_csvs)
    existing_csvs = [p for p in csv_list if p.is_file()]
    if not existing_csvs:
        joined = ", ".join(str(p) for p in csv_list)
        raise FileNotFoundError(
            f"No validation CSV found ({joined}). Run scripts/validate_calibration_45.py first."
        )

    queue: list[tuple[str, Path, dict[str, str]]] = []
    for csv_path in existing_csvs:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if not _parse_bool(row.get("valid_for_infer")):
                    continue
                bucket = infer_bucket_name(csv_path, row.get("label", ""))
                queue.append((bucket, csv_path, row))

    if limit is not None and limit >= 0:
        queue = queue[:limit]

    outputs_dir.mkdir(parents=True, exist_ok=True)
    resolved_log_csv = log_csv or (outputs_dir / "modal_infer_resume_log.csv")
    log_rows: list[dict[str, Any]] = []

    skipped = 0
    uploaded = 0
    failed = 0
    dry_run_pending = 0

    owns_client = client is None and not dry_run
    active_client = client
    if owns_client:
        active_client = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=timeout_sec, write=120.0, pool=30.0)
        )

    try:
        for bucket, _csv_path, row in queue:
            filename = row.get("filename", "")
            rel_path = row.get("relative_path", "")
            sha256 = row.get("sha256", "")
            label = row.get("label", "unknown")
            idx = row.get("index", "")

            existing = (
                None
                if overwrite
                else find_existing_json(outputs_dir, bucket, filename, sha256, relative_path=rel_path)
            )
            if existing is not None:
                skipped += 1
                payload = json.loads(existing.read_text(encoding="utf-8"))
                vf, au, ls = _extract_signal_scores(payload)
                print(f"[SKIP] [{bucket}] {rel_path or filename} -> already exists: {existing.name} (face={vf}, audio={au})")
                log_rows.append(
                    {
                        "bucket": bucket,
                        "index": idx,
                        "filename": filename,
                        "relative_path": rel_path,
                        "sha256": sha256,
                        "label": label,
                        "status": "skipped_existing",
                        "output_json": str(existing),
                        "video_face": vf,
                        "audio_spectrogram": au,
                        "lip_sync": ls,
                        "elapsed_sec": 0.0,
                        "error": "",
                    }
                )
                continue

            fallback_dir = REPO_ROOT / "samples" / "calibration" / (
                "fake_45" if bucket == "fake" else "real_50" if bucket == "real" else bucket
            )
            clip_path = resolve_clip_path(row, fallback_dir)
            target_json = default_output_path(
                outputs_dir, bucket, filename, sha256=sha256, relative_path=rel_path
            )

            if dry_run:
                dry_run_pending += 1
                exists_flag = clip_path.is_file()
                print(f"[DRY-RUN] [{bucket}] would upload {filename} (exists={exists_flag}) -> {target_json.name}")
                log_rows.append(
                    {
                        "bucket": bucket,
                        "index": idx,
                        "filename": filename,
                        "relative_path": rel_path,
                        "sha256": sha256,
                        "label": label,
                        "status": "dry_run_pending",
                        "output_json": str(target_json),
                        "video_face": "",
                        "audio_spectrogram": "",
                        "lip_sync": "",
                        "elapsed_sec": 0.0,
                        "error": "" if exists_flag else f"missing_file:{clip_path}",
                    }
                )
                continue

            if not clip_path.is_file():
                failed += 1
                err_msg = f"Clip file missing on disk: {clip_path}"
                print(f"[FAIL] [{bucket}] {filename} -> {err_msg}")
                log_rows.append(
                    {
                        "bucket": bucket,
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
                _write_resume_log(resolved_log_csv, log_rows)
                continue

            t0 = time.perf_counter()
            try:
                assert active_client is not None
                payload = post_clip_to_modal(
                    client=active_client,
                    endpoint=endpoint,
                    clip_path=clip_path,
                    retries=retries,
                )
                elapsed = round(time.perf_counter() - t0, 2)
                _write_json_atomic(target_json, payload)
                vf, au, ls = _extract_signal_scores(payload)
                uploaded += 1
                print(
                    f"[OK]   [{bucket}] {filename} ({elapsed:.2f}s) -> {target_json.name} "
                    f"(face={vf}, audio={au}, lip={ls})"
                )
                log_rows.append(
                    {
                        "bucket": bucket,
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
                err_msg = str(exc)
                print(f"[FAIL] [{bucket}] {filename} ({elapsed:.2f}s) -> {err_msg}")
                log_rows.append(
                    {
                        "bucket": bucket,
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
                        "error": err_msg,
                    }
                )
            _write_resume_log(resolved_log_csv, log_rows)
    finally:
        if owns_client and active_client is not None:
            active_client.close()

    if not dry_run:
        _write_resume_log(resolved_log_csv, log_rows)

    result = {
        "validation_csvs": [str(p) for p in existing_csvs],
        "outputs_dir": str(outputs_dir),
        "log_csv": str(resolved_log_csv),
        "endpoint": endpoint,
        "valid_rows_considered": len(queue),
        "skipped_existing": skipped,
        "uploaded_ok": uploaded,
        "failed": failed,
        "dry_run_pending": dry_run_pending,
        "dry_run": dry_run,
    }
    print(
        f"\n=== Modal Resume Batch Summary ===\n"
        f"Considered={result['valid_rows_considered']} | Skipped={skipped} | "
        f"Uploaded OK={uploaded} | Failed={failed} | Dry-run pending={dry_run_pending}"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resumable Modal GPU /infer runner for fake_45 and real_50 validation CSVs."
    )
    parser.add_argument(
        "--validation-csvs",
        "--validation-csv",
        dest="validation_csvs",
        nargs="+",
        type=Path,
        default=DEFAULT_VALIDATION_CSVS,
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs",
    )
    parser.add_argument(
        "--log-csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs" / "modal_infer_resume_log.csv",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default=DEFAULT_MODAL_INFER_URL,
    )
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    res = run_modal_batch(
        validation_csvs=args.validation_csvs,
        outputs_dir=args.outputs_dir,
        log_csv=args.log_csv,
        endpoint=args.endpoint,
        timeout_sec=args.timeout,
        retries=args.retries,
        limit=args.limit,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    return 0 if res["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
