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
REAL_FOLDER_TOKEN = "original"


def list_kaggle_dataset_files(dataset: str, kaggle_bin: str) -> list[str]:
    """List remote file paths in a Kaggle dataset using `kaggle datasets files --csv`."""
    all_names: list[str] = []
    page_token: str | None = None

    for _ in range(30):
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


def select_balanced_expansion(
    remote_files: list[str],
    existing_real_names: set[str],
    existing_fake_names: set[str],
    add_real: int = 51,
    add_fake: int = 56,
    fake_generators: tuple[str, ...] = FAKE_GENERATORS,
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

        if REAL_FOLDER_TOKEN in lower_parts:
            if fname not in existing_real_names:
                real_candidates.append(rel)
            continue

        for gen in fake_generators:
            if gen.lower() in lower_parts:
                # Avoid pulling a clip whose exact (gen, filename) or flattened filename already exists
                if fname not in existing_fake_names and f"{gen.lower()}/{fname}" not in existing_fake_names:
                    fake_by_gen[gen].append(rel)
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

    # Top up if any generator had fewer available candidates than quota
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
        "fake_available_by_gen": {g: len(fake_by_gen[g]) for g in fake_generators},
    }


def download_single_kaggle_file(
    kaggle_bin: str,
    dataset: str,
    remote_rel_path: str,
    dest_root: Path,
) -> Path:
    """Download one file from Kaggle preserving its subfolder path under `dest_root`."""
    rel_p = Path(remote_rel_path)
    target_dir = dest_root / rel_p.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / rel_p.name
    if final_path.is_file() and final_path.stat().st_size > 0:
        return final_path

    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        dataset,
        "-f",
        remote_rel_path,
        "-p",
        str(target_dir),
        "--force",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed downloading {remote_rel_path}: {(proc.stderr or proc.stdout).strip()}")

    # Kaggle CLI sometimes wraps single-file downloads as `<filename>.zip`
    zip_path = target_dir / f"{rel_p.name}.zip"
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)

    if not final_path.is_file():
        raise FileNotFoundError(f"Expected downloaded clip not found at {final_path}")
    return final_path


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

    print(
        f"Planned additions: +{len(plan['real'])} real (avail={plan['real_available']}), "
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
