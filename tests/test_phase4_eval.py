"""Unit tests for isolated Phase 4 (DeepFake-Eval-2024) validation and evaluation runner."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_phase4_eval import (  # noqa: E402
    PHASE4_LOCKED_CUTOFF,
    evaluate_phase4,
    is_huntershield_path,
    phase4_clip_json_path,
    run_phase4_infer,
    validate_phase4_dataset,
)


def _make_mp4(dest: Path, color: str = "blue", with_audio: bool = True) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=160x120:d=0.6:r=15",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=0.6", "-c:a", "aac", "-shortest"])
    else:
        cmd.append("-an")
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(dest)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_phase4_allows_deepfake_eval_2024_but_blocks_huntershield() -> None:
    assert is_huntershield_path(Path("samples/phase4/DeepFake-Eval-2024/real/a.mp4")) is False
    assert is_huntershield_path(Path("samples/phase4/HunterShield/leak.mp4")) is True


def test_phase4_end_to_end_isolation_cost_gate_and_locked_055_eval(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    phase4_dir = runs_dir / "phase4"
    dataset_dir = tmp_path / "DeepFake-Eval-2024"
    manifest_csv = tmp_path / "eval_manifest.csv"

    # Sentinel calibration file in parent `runs/` — MUST remain untouched
    calib_sentinel = runs_dir / "modal_infer_fake_1_20261230.json"
    runs_dir.mkdir(parents=True, exist_ok=True)
    calib_sentinel.write_text('{"sentinel": true}', encoding="utf-8")

    r1 = dataset_dir / "vid_real_1.mp4"
    f1 = dataset_dir / "vid_fake_1.mp4"
    hs = dataset_dir / "HunterShield" / "blocked.mp4"
    _make_mp4(r1, color="green", with_audio=False)
    _make_mp4(f1, color="red", with_audio=False)
    _make_mp4(hs, color="yellow", with_audio=False)

    manifest_csv.write_text(
        "Filename,Video Ground Truth\n"
        "vid_real_1.mp4,Real\n"
        "vid_fake_1.mp4,Fake\n",
        encoding="utf-8",
    )

    val_summary = validate_phase4_dataset(
        dataset_dir=dataset_dir,
        phase4_dir=phase4_dir,
        manifest_path=manifest_csv,
    )
    assert val_summary["huntershield_excluded"] == 1
    assert val_summary["valid_for_infer"] == 2
    assert val_summary["valid_labels"] == {"real": 1, "fake": 1, "unknown": 0}
    assert (phase4_dir / "phase4_validation.csv").is_file()

    # Cost gate: live infer without --confirm-modal-gpu must refuse
    with pytest.raises(RuntimeError, match="COST GUARD"):
        run_phase4_infer(phase4_dir=phase4_dir, dry_run=False, confirm_modal_gpu=False)

    # Dry-run succeeds with zero network calls
    dry = run_phase4_infer(phase4_dir=phase4_dir, dry_run=True)
    assert dry["dry_run_pending"] == 2

    # Mocked live infer writes strictly to phase4/clips/
    scores_by_name = {"vid_real_1.mp4": 0.12, "vid_fake_1.mp4": 0.62}

    def handler(request: httpx.Request) -> httpx.Response:
        body_text = request.content.decode("latin-1", errors="ignore")
        prob = 0.62 if "vid_fake_1.mp4" in body_text else 0.12
        return httpx.Response(
            200,
            json={
                "signals": [
                    {
                        "name": "compression_quality",
                        "status": "ok",
                        "backend": "ffprobe_compression_analyzer",
                        "confidence": 1.0,
                        "metrics": {"effective_quality_factor": 1.0, "video_stream_count": 1, "audio_stream_count": 0},
                    },
                    {
                        "name": "video_face",
                        "status": "ok",
                        "backend": "modal_gpu:cuda:ftcn_tt",
                        "fake_probability": prob,
                        "confidence": 0.85,
                    },
                    {
                        "name": "audio_spectrogram",
                        "status": "not_applicable",
                        "backend": "modal_gpu:cuda:wav2vec2_xlsr_ensemble",
                        "fake_probability": None,
                        "confidence": 0.0,
                    },
                ]
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        res = run_phase4_infer(phase4_dir=phase4_dir, client=mock_client)
        assert res["uploaded_ok"] == 2
        assert res["failed"] == 0

        # Second run resumes and skips both clips
        res2 = run_phase4_infer(phase4_dir=phase4_dir, client=mock_client)
        assert res2["skipped_existing"] == 2
        assert res2["uploaded_ok"] == 0
    finally:
        mock_client.close()

    # Evaluate at locked 0.55 cutoff
    report = evaluate_phase4(phase4_dir=phase4_dir, locked_cutoff=PHASE4_LOCKED_CUTOFF)
    assert report["locked_operating_cutoff"] == 0.55
    assert report["metrics"]["video_face"]["roc_auc"] == 1.0
    assert report["metrics"]["video_face"]["tpr_at_cutoff"] == 1.0
    assert report["metrics"]["video_face"]["fpr_at_cutoff"] == 0.0
    assert report["metrics"]["fused"]["tpr_at_cutoff"] == 1.0
    assert (phase4_dir / "phase4_eval_report.json").is_file()
    assert (phase4_dir / "phase4_eval_summary.md").is_file()

    # Parent calibration sentinel must be completely untouched
    assert calib_sentinel.read_text(encoding="utf-8") == '{"sentinel": true}'
    assert len(list(runs_dir.glob("*.json"))) == 1
