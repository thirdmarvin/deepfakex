#!/usr/bin/env python3
"""Create calibration bucket directories and seed fake_45 / real_50 manifest CSVs.

Creates `samples/calibration/fake_45`, `samples/calibration/real_50`, and
`outputs/runs` if missing. Inspects existing files placed inside each bucket
(strictly excluding HunterShield and DeepFake-Eval-2024) and writes/updates
`outputs/runs/fake_45_manifest.csv` and `outputs/runs/real_50_manifest.csv`
with headers:
    clip_id,filename,label,source,generator,notes

Only files actually placed in each bucket are added. Never invents or backfills
labels from model scores.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from validate_calibration_45 import VIDEO_EXTENSIONS, is_excluded_path  # noqa: E402

MANIFEST_COLUMNS = ["clip_id", "filename", "label", "source", "generator", "notes"]


def seed_bucket_manifest(
    bucket_dir: Path,
    manifest_csv: Path,
    bucket_label: str,
    prefix: str,
) -> dict[str, Any]:
    """Ensure bucket_dir and manifest_csv exist and seed rows for files actually in bucket_dir."""
    bucket_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, str]] = []
    seen_filenames: set[str] = set()
    if manifest_csv.is_file():
        with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                fn = (row.get("filename") or "").strip()
                if not fn:
                    continue
                normalized = {col: (row.get(col) or "").strip() for col in MANIFEST_COLUMNS}
                existing_rows.append(normalized)
                seen_filenames.add(fn.lower())

    video_files = sorted(
        p
        for p in bucket_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not is_excluded_path(p)
    )

    added = 0
    next_idx = len(existing_rows) + 1
    for path in video_files:
        rel_name = path.relative_to(bucket_dir).as_posix()
        if rel_name.lower() in seen_filenames or path.name.lower() in seen_filenames:
            continue
        existing_rows.append(
            {
                "clip_id": f"{prefix}_{next_idx:03d}",
                "filename": rel_name,
                "label": bucket_label,
                "source": "",
                "generator": "",
                "notes": "",
            }
        )
        seen_filenames.add(rel_name.lower())
        next_idx += 1
        added += 1

    with manifest_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(existing_rows)

    return {
        "bucket_dir": str(bucket_dir),
        "manifest_csv": str(manifest_csv),
        "files_found": len(video_files),
        "rows_total": len(existing_rows),
        "rows_added": added,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create fake_45 / real_50 calibration buckets and seed manifests."
    )
    parser.add_argument(
        "--fake-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration" / "fake_45",
    )
    parser.add_argument(
        "--real-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration" / "real_50",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs",
    )
    args = parser.parse_args(argv)

    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    fake_res = seed_bucket_manifest(
        bucket_dir=args.fake_dir,
        manifest_csv=args.outputs_dir / "fake_45_manifest.csv",
        bucket_label="fake",
        prefix="fake45",
    )
    real_res = seed_bucket_manifest(
        bucket_dir=args.real_dir,
        manifest_csv=args.outputs_dir / "real_50_manifest.csv",
        bucket_label="real",
        prefix="real50",
    )

    print(
        f"fake_45: dir={fake_res['bucket_dir']} | videos={fake_res['files_found']} | "
        f"manifest_rows={fake_res['rows_total']} (added={fake_res['rows_added']})"
    )
    print(
        f"real_50: dir={real_res['bucket_dir']} | videos={real_res['files_found']} | "
        f"manifest_rows={real_res['rows_total']} (added={real_res['rows_added']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
