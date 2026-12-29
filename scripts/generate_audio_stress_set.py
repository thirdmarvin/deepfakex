#!/usr/bin/env python3
"""Local FFmpeg audio stress-generator for mobile/WhatsApp/social codec calibration.

Generates realistic re-encoded audio stress variants from clean audio clips:
- whatsapp_aac_48k_64k (.m4a): 48 kHz mono AAC 64 kbps (WhatsApp voice/video style)
- phone_aac_48k_128k (.m4a): 48 kHz mono AAC 128 kbps (Android/Redmi camera-roll style)
- social_opus_48k_48k (.ogg): 48 kHz mono Opus 48 kbps (Telegram/WhatsApp voice note style)
- narrowband_8k (.wav): 8 kHz mono telephony/VoIP band-limited PCM

Usage:
    python scripts/generate_audio_stress_set.py --input-dir samples/calibration/real_audio --output-dir samples/calibration/stress_audio
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepfakex.forensics import parse_ffprobe_metadata, run_ffprobe  # noqa: E402

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".mp4", ".ogg", ".aac", ".opus", ".webm"}

STRESS_PROFILES: dict[str, dict[str, Any]] = {
    "whatsapp_aac_48k_64k": {
        "ext": ".m4a",
        "args": ["-vn", "-c:a", "aac", "-b:a", "64k", "-ar", "48000", "-ac", "1", "-map_metadata", "-1"],
    },
    "phone_aac_48k_128k": {
        "ext": ".m4a",
        "args": ["-vn", "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "1"],
    },
    "social_mp3_44k_96k": {
        "ext": ".mp3",
        "args": ["-vn", "-c:a", "libmp3lame", "-b:a", "96k", "-ar", "44100", "-ac", "1", "-map_metadata", "-1"],
    },
    "social_opus_48k_48k": {
        "ext": ".ogg",
        "args": ["-vn", "-c:a", "libopus", "-b:a", "48k", "-ar", "48000", "-ac", "1", "-map_metadata", "-1"],
    },
    "webrtc_webm_opus_48k_48k": {
        "ext": ".webm",
        "args": ["-vn", "-c:a", "libopus", "-b:a", "48k", "-ar", "48000", "-ac", "1", "-map_metadata", "-1"],
    },
    "narrowband_8k": {
        "ext": ".wav",
        "args": ["-vn", "-c:a", "pcm_s16le", "-ar", "8000", "-ac", "1"],
    },
}


def generate_audio_stress_variants(
    input_dir: Path,
    output_dir: Path,
    profiles: tuple[str, ...] = ("whatsapp_aac_48k_64k", "phone_aac_48k_128k"),
    overwrite: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> list[dict[str, Any]]:
    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    resolved_ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not resolved_ffmpeg:
        raise RuntimeError("ffmpeg was not found on PATH. Install FFmpeg first.")

    output_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )

    entries: list[dict[str, Any]] = []
    for src in sources:
        for profile_name in profiles:
            if profile_name not in STRESS_PROFILES:
                raise ValueError(f"Unknown stress profile: {profile_name}")
            spec = STRESS_PROFILES[profile_name]
            dst = output_dir / f"{src.stem}_{profile_name}{spec['ext']}"

            if dst.exists() and not overwrite:
                status = "skipped_existing"
            else:
                cmd = [
                    resolved_ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    *spec["args"],
                    str(dst),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg failed for {src.name} ({profile_name}): {proc.stderr.strip()}"
                    )
                status = "generated"

            meta: dict[str, Any] = {}
            if resolved_ffprobe:
                raw = run_ffprobe(dst, ffprobe_bin=resolved_ffprobe, timeout_sec=15)
                parsed = parse_ffprobe_metadata(raw, include_raw=False)
                aud = parsed.audio_streams[0] if parsed.audio_streams else None
                meta = {
                    "audio_codec": aud.codec_name if aud else None,
                    "sample_rate": aud.sample_rate if aud else None,
                    "channels": aud.channels if aud else None,
                    "audio_bit_rate": aud.bit_rate if aud else None,
                    "duration_sec": parsed.duration_sec,
                }

            entries.append(
                {
                    "source": src.name,
                    "profile": profile_name,
                    "output": dst.name,
                    "status": status,
                    "size_bytes": dst.stat().st_size,
                    **meta,
                }
            )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "profiles": list(profiles),
        "count": len(entries),
        "items": entries,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate local FFmpeg audio stress variants.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration" / "real_audio",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration" / "stress_audio",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["whatsapp_aac_48k_64k", "phone_aac_48k_128k"],
        choices=list(STRESS_PROFILES.keys()),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    entries = generate_audio_stress_variants(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        profiles=tuple(args.profiles),
        overwrite=args.overwrite,
    )
    print(f"Generated {len(entries)} stress audio file(s) in {args.output_dir}.")
    for item in entries:
        print(
            f"  [{item['status']}] {item['source']} -> {item['output']} "
            f"(codec={item.get('audio_codec')}, sr={item.get('sample_rate')}, bps={item.get('audio_bit_rate')})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
