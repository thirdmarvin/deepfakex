#!/usr/bin/env python3
"""Read-only helper to pick the highest-contrast 1 Real (<0.35) + 1 Fake (>=0.55) demo pair from Phase 4 logs."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHASE4_DIR = REPO_ROOT / "outputs" / "runs" / "phase4"


def _safe_float(val: Any) -> float | None:
    if val is None or val == "" or str(val).strip().lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pick the best high-contrast 1 Real + 1 Fake demo pair from outputs/runs/phase4/."
    )
    parser.add_argument("--phase4-dir", type=Path, default=DEFAULT_PHASE4_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    log_csv = args.phase4_dir / "phase4_resume_log.csv"
    val_csv = args.phase4_dir / "phase4_validation.csv"
    if not log_csv.is_file():
        print(f"ERROR: Phase 4 resume log not found at {log_csv}", file=sys.stderr)
        return 1

    val_by_sha: dict[str, dict[str, str]] = {}
    if val_csv.is_file():
        with val_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                sha = (row.get("sha256") or "").strip().lower()
                if sha:
                    val_by_sha[sha] = row

    reals: list[dict[str, Any]] = []
    fakes: list[dict[str, Any]] = []

    with log_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            status = (row.get("status") or "").strip().lower()
            if status not in {"ok", "skipped_existing"}:
                continue
            vf = _safe_float(row.get("video_face"))
            if vf is None:
                continue
            label = (row.get("label") or "").strip().lower()
            sha = (row.get("sha256") or "").strip().lower()
            vmeta = val_by_sha.get(sha, {})
            item = {
                "filename": row.get("filename", ""),
                "relative_path": row.get("relative_path", ""),
                "abs_path": vmeta.get("abs_path", ""),
                "duration_sec": vmeta.get("duration_sec", ""),
                "video_face": vf,
                "audio_spectrogram": _safe_float(row.get("audio_spectrogram")),
            }
            if label == "real":
                reals.append(item)
            elif label == "fake":
                fakes.append(item)

    reals.sort(key=lambda r: r["video_face"])
    fakes.sort(key=lambda r: r["video_face"], reverse=True)

    print("=== Top Lowest-Scoring REAL Clips (< 0.35 Likely Real) ===")
    for i, r in enumerate(reals[: args.top_k], start=1):
        print(
            f"  {i}. face={r['video_face']:.4f} | dur={r['duration_sec'] or '?'}s | "
            f"{r['relative_path']} ({r['abs_path']})"
        )

    print("\n=== Top Highest-Scoring FAKE Clips (>= 0.55 Likely Fake) ===")
    for i, f in enumerate(fakes[: args.top_k], start=1):
        print(
            f"  {i}. face={f['video_face']:.4f} | dur={f['duration_sec'] or '?'}s | "
            f"{f['relative_path']} ({f['abs_path']})"
        )

    if reals and fakes:
        best_r, best_f = reals[0], fakes[0]
        gap = best_f["video_face"] - best_r["video_face"]
        print("\n=== Recommended 2-Sample Demo Pair ===")
        print(f"  REAL : {best_r['relative_path']} -> video_face={best_r['video_face']:.4f} (< 0.35 Likely Real)")
        print(f"  FAKE : {best_f['relative_path']} -> video_face={best_f['video_face']:.4f} (>= 0.55 Likely Fake)")
        print(f"  GAP  : +{gap:.4f} separation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
