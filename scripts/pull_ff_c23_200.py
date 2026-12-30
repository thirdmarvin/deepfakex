#!/usr/bin/env python3
"""Pull +51 real and +56 fake clips from Kaggle `xdxd003/ff-c23` to reach 200 balanced clips (100 real / 100 fake).

Preserves subfolder structure under `samples/calibration/real_50` and
`samples/calibration/fake_45` so identical filenames across FaceForensics++
manipulation methods (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`)
never overwrite each other.

Skips any filename already present in the target bucket (either flattened at top
level or in a subfolder). Strictly excludes HunterShield and DeepFake-Eval-2024.

Usage:
    # Preview the exact +51 real and +56 fake files to download (zero network downloads)
    python scripts/pull_ff_c23_200.py --dry-run

    # Execute the selective download via Kaggle CLI
    python scripts/pull_ff_c23_200.py
"""

from __future__ import annotations

import argparse
import csv
import io
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from validate_calibration_45 import VIDEO_EXTENSIONS, is_excluded_path  # noqa: E402

DEFAULT_DATASET = "xdxd003/ff-c23"
FAKE_GENERATORS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
REAL_FOLDER_TOKENS = ("original", "original_sequences", "real", "actors")


def list_kaggle_dataset_files(
    dataset: str,
    kaggle_bin: str,
    max_pages: int = 120,
) -> list[str]:
    """List remote file paths in a Kaggle dataset using `kaggle datasets files --csv`."""
    all_names: list[str] = []
    page_token: str | None = None

    for _ in range(max_pages):
        cmd = [kaggle_bin, "datasets", "files", dataset, "--csv", "--page-size", "200"]
        if page_token:
            cmd.extend(["--page-token", page_token])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"kaggle datasets files failed: {(proc.stderr or proc.stdout).strip()}")

        lines = proc.stdout.splitlines()
        next_token: str | None = None
        csv_lines: list[str] = []
        for line in lines:
            if line.startswith("Next Page Token ="):
                tok = line.split("=", 1)[1].strip()
                if tok and tok.lower() != "none":
                    next_token = tok
            elif line.strip():
                csv_lines.append(line)

        if csv_lines:
            reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
            for row in reader:
                name = (row.get("name") or "").strip()
                if name and Path(name).suffix.lower() in VIDEO_EXTENSIONS:
                    all_names.append(name.replace("\\", "/"))

        if not next_token or next_token == page_token:
            break
        page_token = next_token

    return sorted(set(all_names))


def _infer_ff_root_prefix(remote_files: list[str]) -> str:
    """Infer root prefix like `FaceForensics++_C23` from listed remote paths."""
    for rel in remote_files:
        parts = rel.split("/")
        if len(parts) >= 3:
            return parts[0]
    return "FaceForensics++_C23"


def select_balanced_expansion(
    remote_files: list[str],
    existing_real_names: set[str],
    existing_fake_names: set[str],
    add_real: int = 51,
    add_fake: int = 56,
    fake_generators: tuple[str, ...] = FAKE_GENERATORS,
    allow_ff_original_fallback: bool = True,
) -> dict[str, Any]:
    """Pick +add_real from `original` and +add_fake spread evenly across the 4 FF++ generators."""
    real_candidates: list[str] = []
    fake_by_gen: dict[str, list[str]] = defaultdict(list)

    for rel in remote_files:
        if is_excluded_path(Path(rel)):
            continue
        parts = rel.split("/")
        fname = parts[-1].lower()
        lower_parts = [p.lower() for p in parts[:-1]]

        if any(tok in lower_parts for tok in REAL_FOLDER_TOKENS):
            if fname not in existing_real_names and rel.lower() not in existing_real_names:
                real_candidates.append(rel)
            continue

        for gen in fake_generators:
            if gen.lower() in lower_parts:
                if fname not in existing_fake_names and f"{gen.lower()}/{fname}" not in existing_fake_names:
                    fake_by_gen[gen].append(rel)
                break

    # Fallback: in xdxd003/ff-c23, lowercase `original/` sorts after uppercase manipulation folders
    # (6,000+ files in). If Kaggle API pagination stops before `original/`, generate standard
    # FF++ original clip paths (`000.mp4`..`999.mp4`) skipping already-present real filenames.
    real_fallback_used = False
    if len(real_candidates) < add_real and allow_ff_original_fallback:
        prefix = _infer_ff_root_prefix(remote_files)
        seen_real = set(real_candidates)
        for idx in range(1000):
            fname = f"{idx:03d}.mp4"
            rel = f"{prefix}/original/{fname}"
            if fname.lower() in existing_real_names or rel.lower() in existing_real_names or rel in seen_real:
                continue
            real_candidates.append(rel)
            seen_real.add(rel)
            real_fallback_used = True
            if len(real_candidates) >= add_real:
                break

    selected_real = real_candidates[:add_real]

    # Spread add_fake evenly across fake_generators (e.g. 56 / 4 = 14 each), topping up from remaining if needed
    per_gen_base = add_fake // len(fake_generators)
    remainder = add_fake % len(fake_generators)
    selected_fake: list[tuple[str, str]] = []
    used_rel: set[str] = set()

    for idx, gen in enumerate(fake_generators):
        quota = per_gen_base + (1 if idx < remainder else 0)
        picks = fake_by_gen[gen][:quota]
        for rel in picks:
            selected_fake.append((gen, rel))
            used_rel.add(rel)

    if len(selected_fake) < add_fake:
        for gen in fake_generators:
            for rel in fake_by_gen[gen]:
                if len(selected_fake) >= add_fake:
                    break
                if rel not in used_rel:
                    selected_fake.append((gen, rel))
                    used_rel.add(rel)

    return {
        "real": selected_real,
        "fake": selected_fake,
        "real_available": len(real_candidates),
        "real_fallback_used": real_fallback_used,
        "fake_available_by_gen": {g: len(fake_by_gen[g]) for g in fake_generators},
    }


def _locate_downloaded_video(stage_dir: Path, expected_filename: str) -> Path | None:
    """Extract any .zip archives in stage_dir and locate the downloaded video file."""
    # Extract any zip files Kaggle CLI may have created (flat or nested)
    for zp in list(stage_dir.rglob("*.zip")):
        if zp.is_file() and zp.stat().st_size > 0:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(zp.parent)
            zp.unlink(missing_ok=True)

    # 1. Exact filename match (case-insensitive) anywhere under stage_dir
    expected_lower = expected_filename.lower()
    for p in sorted(stage_dir.rglob("*")):
        if p.is_file() and p.stat().st_size > 0 and p.name.lower() == expected_lower:
            return p

    # 2. Fallback: single non-empty video file anywhere under stage_dir
    video_files = [
        p
        for p in sorted(stage_dir.rglob("*"))
        if p.is_file() and p.stat().st_size > 0 and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if len(video_files) == 1:
        return video_files[0]
    return None


def download_single_kaggle_file(
    kaggle_bin: str,
    dataset: str,
    remote_rel_path: str,
    dest_root: Path,
) -> Path:
    """Download one file from Kaggle into a staging dir and move it cleanly to `dest_root / remote_rel_path`."""
    rel_p = Path(remote_rel_path)
    final_path = dest_root / rel_p
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if final_path.is_file() and final_path.stat().st_size > 0:
        return final_path

    stage_dir = Path(tempfile.mkdtemp(prefix="kaggle_dl_", dir=str(final_path.parent)))
    try:
        cmd = [
            kaggle_bin,
            "datasets",
            "download",
            dataset,
            "-f",
            remote_rel_path,
            "-p",
            str(stage_dir),
            "--force",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed downloading {remote_rel_path}: {(proc.stderr or proc.stdout).strip()}"
            )

        found = _locate_downloaded_video(stage_dir, rel_p.name)
        if found is None:
            actual = [str(p.relative_to(stage_dir)) for p in stage_dir.rglob("*") if p.is_file()]
            raise FileNotFoundError(
                f"Expected downloaded clip '{rel_p.name}' not found for '{remote_rel_path}'. "
                f"Kaggle wrote: {actual}"
            )

        shutil.move(str(found), str(final_path))
        return final_path
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _collect_existing_names(bucket_dir: Path) -> tuple[int, set[str]]:
    if not bucket_dir.is_dir():
        return 0, set()
    files = [
        p
        for p in bucket_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not is_excluded_path(p)
    ]
    names: set[str] = set()
    for p in files:
        names.add(p.name.lower())
        rel = p.relative_to(bucket_dir).as_posix().lower()
        names.add(rel)
    return len(files), names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Expand DeepfakeX calibration buckets to 200 balanced clips (100 real / 100 fake)."
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--real-dir", type=Path, default=REPO_ROOT / "samples" / "calibration" / "real_50")
    parser.add_argument("--fake-dir", type=Path, default=REPO_ROOT / "samples" / "calibration" / "fake_45")
    parser.add_argument("--add-real", type=int, default=51)
    parser.add_argument("--add-fake", type=int, default=56)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        print("ERROR: `kaggle` CLI not found on PATH. Activate .venv where kaggle is installed.", file=sys.stderr)
        return 1

    real_existing_count, real_names = _collect_existing_names(args.real_dir)
    fake_existing_count, fake_names = _collect_existing_names(args.fake_dir)
    print(f"Existing clips: real={real_existing_count}, fake={fake_existing_count}")

    print(f"Listing remote files from {args.dataset} ...")
    remote_files = list_kaggle_dataset_files(args.dataset, kaggle_bin)
    plan = select_balanced_expansion(
        remote_files=remote_files,
        existing_real_names=real_names,
        existing_fake_names=fake_names,
        add_real=args.add_real,
        add_fake=args.add_fake,
    )

    gen_counts: dict[str, int] = defaultdict(int)
    for gen, _ in plan["fake"]:
        gen_counts[gen] += 1

    fb_note = " [ff++ original/000..999 fallback]" if plan["real_fallback_used"] else ""
    print(
        f"Planned additions: +{len(plan['real'])} real (avail={plan['real_available']}{fb_note}), "
        f"+{len(plan['fake'])} fake ({dict(gen_counts)})"
    )
    if args.dry_run:
        for r in plan["real"][:5]:
            print(f"  [DRY-RUN real] {r}")
        for g, f in plan["fake"][:8]:
            print(f"  [DRY-RUN fake/{g}] {f}")
        print("(Dry-run complete — zero files downloaded.)")
        return 0

    for idx, rel in enumerate(plan["real"], start=1):
        dst = download_single_kaggle_file(kaggle_bin, args.dataset, rel, args.real_dir)
        print(f"[REAL {idx:02d}/{len(plan['real'])}] {dst.relative_to(args.real_dir)}")

    for idx, (gen, rel) in enumerate(plan["fake"], start=1):
        dst = download_single_kaggle_file(kaggle_bin, args.dataset, rel, args.fake_dir)
        print(f"[FAKE {idx:02d}/{len(plan['fake'])}] ({gen}) {dst.relative_to(args.fake_dir)}")

    new_real, _ = _collect_existing_names(args.real_dir)
    new_fake, _ = _collect_existing_names(args.fake_dir)
    print(f"\nDone! Updated bucket counts: real={new_real}, fake={new_fake} (total={new_real + new_fake}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
