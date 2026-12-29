#!/usr/bin/env python3
"""Create WhatsApp/social-style re-compressed stress-set copies (CRF 32, 720p max).

Scans samples/real and samples/fake for video files, re-encodes them into
samples/compressed with H.264 CRF 32, 720p max resolution (never upscaling),
96 kbps AAC audio, and stripped container metadata, then writes a manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
SCALE_FILTER = (
    "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease,"
    "scale=trunc(iw/2)*2:trunc(ih/2)*2"
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_ffmpeg_command(
    ffmpeg_bin: str,
    src: Path,
    dst: Path,
    crf: int = 32,
    audio_bitrate: str = "96k",
    strip_metadata: bool = True,
) -> list[str]:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        SCALE_FILTER,
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        audio_bitrate,
        "-ac",
        "2",
        "-ar",
        "44100",
        "-movflags",
        "+faststart",
    ]
    if strip_metadata:
        cmd.extend(["-map_metadata", "-1"])
    cmd.append(str(dst))
    return cmd


def recompress_directory(
    samples_root: Path,
    crf: int = 32,
    audio_bitrate: str = "96k",
    strip_metadata: bool = True,
    overwrite: bool = False,
    dry_run: bool = False,
    ffmpeg_bin: str | None = None,
) -> list[dict[str, Any]]:
    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved_ffmpeg:
        raise RuntimeError("ffmpeg was not found on PATH. Install FFmpeg first.")

    compressed_dir = samples_root / "compressed"
    compressed_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for split in ("real", "fake"):
        split_dir = samples_root / split
        if not split_dir.exists():
            continue
        for src in sorted(split_dir.iterdir()):
            if not src.is_file() or src.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            out_name = f"{split}_{src.stem}_crf{crf}_720p.mp4"
            dst = compressed_dir / out_name
            cmd = build_ffmpeg_command(
                ffmpeg_bin=resolved_ffmpeg,
                src=src,
                dst=dst,
                crf=crf,
                audio_bitrate=audio_bitrate,
                strip_metadata=strip_metadata,
            )

            if dry_run:
                entries.append(
                    {
                        "split": split,
                        "source": str(src),
                        "output": str(dst),
                        "status": "dry_run",
                        "command": cmd,
                    }
                )
                continue

            if dst.exists() and not overwrite:
                status = "skipped_existing"
            else:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg failed on {src.name} (code {proc.returncode}): "
                        f"{proc.stderr.strip()}"
                    )
                status = "recompressed"

            src_size = src.stat().st_size
            dst_size = dst.stat().st_size
            entries.append(
                {
                    "split": split,
                    "source": str(src.relative_to(samples_root)),
                    "output": str(dst.relative_to(samples_root)),
                    "status": status,
                    "crf": crf,
                    "max_height": 720,
                    "audio_bitrate": audio_bitrate,
                    "strip_metadata": strip_metadata,
                    "source_size_bytes": src_size,
                    "output_size_bytes": dst_size,
                    "compression_ratio": round(dst_size / src_size, 4) if src_size else None,
                    "source_sha256": sha256_file(src),
                    "output_sha256": sha256_file(dst),
                }
            )

    if not dry_run:
        manifest_path = compressed_dir / "manifest.json"
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "profile": "whatsapp_social_crf32_720p",
            "count": len(entries),
            "items": entries,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return entries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Re-compress samples/real and samples/fake to WhatsApp/social stress copies."
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=repo_root / "samples",
        help="Path to the samples/ directory (default: <repo>/samples)",
    )
    parser.add_argument("--crf", type=int, default=32, help="H.264 CRF value (default: 32)")
    parser.add_argument(
        "--audio-bitrate",
        default="96k",
        help="AAC audio bitrate (default: 96k)",
    )
    parser.add_argument(
        "--keep-metadata",
        action="store_true",
        help="Keep container metadata instead of stripping it like social platforms",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-encode even if the output file already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned conversions without invoking ffmpeg",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    entries = recompress_directory(
        samples_root=args.samples_dir,
        crf=args.crf,
        audio_bitrate=args.audio_bitrate,
        strip_metadata=not args.keep_metadata,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(f"Processed {len(entries)} video(s) from {args.samples_dir}.")
    for item in entries:
        print(f"  [{item['status']}] {item['source']} -> {item['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
