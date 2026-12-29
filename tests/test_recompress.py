"""End-to-end tests for the WhatsApp/social CRF 32 / 720p re-compression script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from deepfakex.forensics import analyze_media_file

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from recompress_stress_set import recompress_directory  # noqa: E402


def _make_1080p_clip(target: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=2:size=1920x1080:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-metadata",
        "comment=strip_me_on_recompress",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def test_recompress_caps_resolution_at_720p_and_strips_metadata(tmp_path: Path) -> None:
    samples_root = tmp_path / "samples"
    (samples_root / "real").mkdir(parents=True)
    (samples_root / "fake").mkdir(parents=True)

    src = _make_1080p_clip(samples_root / "real" / "clip01.mp4")

    entries = recompress_directory(samples_root=samples_root, crf=32)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["status"] == "recompressed"
    assert entry["source_sha256"] != entry["output_sha256"]

    compressed_file = samples_root / entry["output"]
    assert compressed_file.is_file()

    dossier = analyze_media_file(compressed_file)
    assert len(dossier.media.video_streams) == 1
    vstream = dossier.media.video_streams[0]
    assert vstream.width == 1280
    assert vstream.height == 720
    assert vstream.codec_name == "h264"
    assert "comment" not in dossier.media.tags

    manifest_path = samples_root / "compressed" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["count"] == 1
    assert manifest["items"][0]["output_sha256"] == dossier.sha256
    assert src.stat().st_size > 0
