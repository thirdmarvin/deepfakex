#!/usr/bin/env python3
"""Local CPU-only AASIST voice calibration batch scorer (zero Modal GPU calls).

Compares samples/calibration/fake_audio vs. samples/calibration/real_audio using
the exact production DeepfakeX AASIST preprocessing (16 kHz mono, per-window DC
removal, anti-clipping normalization, 64,600-sample active-speech windows, median
aggregation) and prints a per-file table, summary stats, ROC-AUC, and threshold sweep.

Usage (PowerShell in C:\\deepfakex):
    python scripts/calibrate_aasist_local.py --refs-dir "C:\\Users\\iMile.DXBIMILE00424\\Downloads\\refs"
    python scripts/calibrate_aasist_local.py --refs-dir "C:\\Users\\iMile.DXBIMILE00424\\Downloads\\refs" --aac-stress
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepfakex.detectors import _extract_mono_pcm  # noqa: E402
from gpu_worker.adapters import AASIST_MODEL_CONFIG, preprocess_aasist_audio  # noqa: E402

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".mp4", ".ogg", ".aac", ".opus", ".mov"}


def compute_roc_auc(real_scores: list[float], fake_scores: list[float]) -> float | None:
    """Exact Mann-Whitney U ROC-AUC in pure NumPy (no sklearn dependency)."""
    if not real_scores or not fake_scores:
        return None
    wins = 0.0
    total = len(real_scores) * len(fake_scores)
    for f_s in fake_scores:
        for r_s in real_scores:
            if f_s > r_s:
                wins += 1.0
            elif f_s == r_s:
                wins += 0.5
    return round(wins / total, 4)


def summarize_calibration(
    rows: list[dict[str, Any]],
    cutoff: float = 0.65,
    thresholds: tuple[float, ...] = (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
) -> dict[str, Any]:
    """Compute per-class stats, separation gap, ROC-AUC, and threshold sweep."""
    real_scores = [
        float(r["aasist_score"])
        for r in rows
        if r["label"] == "real" and r.get("aasist_score") is not None
    ]
    fake_scores = [
        float(r["aasist_score"])
        for r in rows
        if r["label"] == "fake" and r.get("aasist_score") is not None
    ]
    aac_real_scores = [
        float(r["aasist_score"])
        for r in rows
        if r["label"] == "real_aac_stress" and r.get("aasist_score") is not None
    ]

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(vals)),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    real_stats = _stats(real_scores)
    fake_stats = _stats(fake_scores)
    aac_stats = _stats(aac_real_scores)

    fpr_at_cutoff = (
        round(sum(1 for s in real_scores if s > cutoff) / len(real_scores), 4)
        if real_scores
        else None
    )
    tpr_at_cutoff = (
        round(sum(1 for s in fake_scores if s > cutoff) / len(fake_scores), 4)
        if fake_scores
        else None
    )

    sep_median = (
        round(fake_stats["median"] - real_stats["median"], 4)
        if fake_stats["median"] is not None and real_stats["median"] is not None
        else None
    )
    sep_mean = (
        round(fake_stats["mean"] - real_stats["mean"], 4)
        if fake_stats["mean"] is not None and real_stats["mean"] is not None
        else None
    )

    sweep: list[dict[str, Any]] = []
    best_th: dict[str, Any] | None = None
    for th in thresholds:
        fpr = (
            round(sum(1 for s in real_scores if s > th) / len(real_scores), 4)
            if real_scores
            else None
        )
        tpr = (
            round(sum(1 for s in fake_scores if s > th) / len(fake_scores), 4)
            if fake_scores
            else None
        )
        bal_acc = (
            round(0.5 * (tpr + (1.0 - fpr)), 4)
            if tpr is not None and fpr is not None
            else None
        )
        entry = {"threshold": th, "tpr": tpr, "fpr": fpr, "balanced_accuracy": bal_acc}
        sweep.append(entry)
        if bal_acc is not None and (
            best_th is None
            or bal_acc > best_th["balanced_accuracy"]
            or (bal_acc == best_th["balanced_accuracy"] and (fpr or 1.0) < (best_th["fpr"] or 1.0))
        ):
            best_th = entry

    return {
        "cutoff": cutoff,
        "real": real_stats,
        "fake": fake_stats,
        "real_aac_stress": aac_stats if aac_real_scores else None,
        "separation_gap_median": sep_median,
        "separation_gap_mean": sep_mean,
        "roc_auc": compute_roc_auc(real_scores, fake_scores),
        "fpr_at_cutoff": fpr_at_cutoff,
        "tpr_at_cutoff": tpr_at_cutoff,
        "best_threshold": best_th,
        "threshold_sweep": sweep,
    }


def _load_aasist_cpu(refs_dir: Path, checkpoint_path: Path):
    import torch

    module_path = refs_dir / "aasist" / "models" / "AASIST.py"
    if not module_path.is_file():
        raise FileNotFoundError(
            f"AASIST.py not found at {module_path}. Pass --refs-dir pointing to your refs folder."
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"AASIST checkpoint not found at {checkpoint_path}. Pass --checkpoint explicitly."
        )

    spec = importlib.util.spec_from_file_location("deepfakex_aasist_local", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.Model(AASIST_MODEL_CONFIG)
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.to("cpu")
    model.eval()
    return model


def _score_file_cpu(
    file_path: Path,
    label: str,
    model: Any,
    ffmpeg_bin: str,
) -> dict[str, Any]:
    import torch

    pcm = _extract_mono_pcm(file_path, ffmpeg_bin, sample_rate=16000)
    if pcm is None or len(pcm) < 1600:
        return {
            "filename": file_path.name,
            "label": label,
            "aasist_score": None,
            "logit_diff": None,
            "active_windows": 0,
            "error": "Failed to decode >= 1600 PCM samples",
        }

    nb_samp = int(AASIST_MODEL_CONFIG["nb_samp"])
    windows, stats = preprocess_aasist_audio(pcm, nb_samp=nb_samp)
    batch = torch.from_numpy(np.stack(windows)).float()
    with torch.inference_mode():
        _, logits = model(batch)
        probs = torch.softmax(logits, dim=-1)
        spoof_probs = probs[:, 0].cpu().numpy()
        logit_diffs = (logits[:, 0] - logits[:, 1]).cpu().numpy()

    return {
        "filename": file_path.name,
        "label": label,
        "aasist_score": round(float(np.median(spoof_probs)), 4),
        "mean_score": round(float(np.mean(spoof_probs)), 4),
        "logit_diff": round(float(np.median(logit_diffs)), 4),
        "active_windows": stats["active_windows"],
        "total_windows": stats["total_windows"],
        "peak_abs_before_norm": stats["peak_abs_before_norm"],
        "rms_mean": stats["rms_mean"],
    }


def _transcode_aac_48k(src: Path, dst: Path, ffmpeg_bin: str) -> None:
    """Simulate Redmi Note 15 / WhatsApp 48 kHz 96 kbps AAC mobile audio compression."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-ar",
        "48000",
        "-ac",
        "1",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def _resolve_default_refs_dir() -> Path:
    env_refs = os.environ.get("DEEPFAKEX_REFS_DIR", "").strip()
    if env_refs:
        return Path(env_refs).expanduser()
    for candidate in (
        Path(r"C:\Users\iMile.DXBIMILE00424\Downloads\refs"),
        REPO_ROOT.parent / "refs",
    ):
        if candidate.is_dir():
            return candidate
    return REPO_ROOT.parent / "refs"


def _print_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    cutoff = summary["cutoff"]
    print("\n### Per-File AASIST Local CPU Scores")
    print("| filename | label | aasist_score | logit_diff | active_win | flag@cutoff |")
    print("| :--- | :--- | ---: | ---: | ---: | :--- |")
    for r in rows:
        score = r.get("aasist_score")
        ld = r.get("logit_diff")
        score_s = f"{score:.4f}" if isinstance(score, float) else "ERR"
        ld_s = f"{ld:+.3f}" if isinstance(ld, float) else "—"
        flagged = "FLAGGED" if isinstance(score, float) and score > cutoff else "pass"
        print(
            f"| {r['filename']} | {r['label']} | {score_s} | {ld_s} | "
            f"{r.get('active_windows', 0)}/{r.get('total_windows', 0)} | {flagged} |"
        )

    print("\n### Summary Stats")
    print(f"- **Real audio ({summary['real']['count']}):** mean={summary['real']['mean']}, median={summary['real']['median']}, range=[{summary['real']['min']}, {summary['real']['max']}]")
    print(f"- **Fake audio ({summary['fake']['count']}):** mean={summary['fake']['mean']}, median={summary['fake']['median']}, range=[{summary['fake']['min']}, {summary['fake']['max']}]")
    if summary.get("real_aac_stress"):
        s = summary["real_aac_stress"]
        print(f"- **Real audio 48kHz AAC stress ({s['count']}):** mean={s['mean']}, median={s['median']}, range=[{s['min']}, {s['max']}]")
    print(f"- **Separation gap:** median={summary['separation_gap_median']}, mean={summary['separation_gap_mean']}")
    print(f"- **ROC-AUC:** {summary['roc_auc']}")
    print(f"- **At current cutoff ({cutoff:.2f}):** TPR={summary['tpr_at_cutoff']}, FPR={summary['fpr_at_cutoff']}")
    if summary.get("best_threshold"):
        bt = summary["best_threshold"]
        print(
            f"- **Best balanced-accuracy threshold:** {bt['threshold']:.2f} "
            f"(TPR={bt['tpr']}, FPR={bt['fpr']}, bal_acc={bt['balanced_accuracy']})"
        )

    print("\n### Threshold Sweep")
    print("| threshold | TPR (fake caught) | FPR (real falsely flagged) | balanced_acc |")
    print("| ---: | ---: | ---: | ---: |")
    for item in summary["threshold_sweep"]:
        print(
            f"| {item['threshold']:.2f} | {item['tpr']} | {item['fpr']} | {item['balanced_accuracy']} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local CPU-only AASIST calibration batch scorer.")
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration",
        help="Directory containing fake_audio/ and real_audio/ subfolders",
    )
    parser.add_argument(
        "--refs-dir",
        type=Path,
        default=_resolve_default_refs_dir(),
        help="Directory containing cloned aasist/ repo",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to AASIST.pth (default: <refs-dir>/aasist/models/weights/AASIST.pth)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=0.65,
        help="Current fake threshold cutoff to evaluate FPR/TPR (default: 0.65)",
    )
    parser.add_argument(
        "--aac-stress",
        action="store_true",
        help="Also transcode real_audio clips to 48 kHz 96 kbps AAC to measure mobile codec shift",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs" / "aasist_calibration_report.json",
        help="Path to write JSON calibration report",
    )
    args = parser.parse_args(argv)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg was not found on PATH. Install FFmpeg first.")

    ckpt = args.checkpoint or (args.refs_dir / "aasist" / "models" / "weights" / "AASIST.pth")
    fake_dir = args.calibration_dir / "fake_audio"
    real_dir = args.calibration_dir / "real_audio"

    fake_files = sorted(
        p for p in fake_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ) if fake_dir.is_dir() else []
    real_files = sorted(
        p for p in real_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ) if real_dir.is_dir() else []

    if not fake_files and not real_files:
        raise FileNotFoundError(
            f"No audio files found under {fake_dir} or {real_dir}."
        )

    print(f"Loading AASIST on local CPU from {ckpt} ...")
    model = _load_aasist_cpu(args.refs_dir, ckpt)

    rows: list[dict[str, Any]] = []
    for f in real_files:
        rows.append(_score_file_cpu(f, "real", model, ffmpeg_bin))
    for f in fake_files:
        rows.append(_score_file_cpu(f, "fake", model, ffmpeg_bin))

    if args.aac_stress and real_files:
        with tempfile.TemporaryDirectory() as tmpdir:
            for f in real_files:
                aac_copy = Path(tmpdir) / f"{f.stem}_48k_aac.m4a"
                _transcode_aac_48k(f, aac_copy, ffmpeg_bin)
                rows.append(_score_file_cpu(aac_copy, "real_aac_stress", model, ffmpeg_bin))

    summary = summarize_calibration(rows, cutoff=args.cutoff)
    _print_report(rows, summary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt),
        "calibration_dir": str(args.calibration_dir),
        "summary": summary,
        "files": rows,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
