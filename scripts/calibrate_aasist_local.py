#!/usr/bin/env python3
"""Local CPU-only AASIST voice calibration batch scorer (zero Modal GPU calls).

Breaks out clean_real, mobile_real, and per-fake slices, captures ffprobe audio
metadata per file, enforces strict=True AASIST checkpoint loading, and reports
separate ROC-AUC / FPR / TPR metrics for clean_real vs. fake and mobile_real vs. fake.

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
from deepfakex.forensics import parse_ffprobe_metadata, run_ffprobe  # noqa: E402
from gpu_worker.adapters import AASIST_MODEL_CONFIG, preprocess_aasist_audio  # noqa: E402

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".mp4", ".ogg", ".aac", ".opus", ".mov", ".webm"}
MOBILE_EXTENSIONS = {".mp4", ".mov", ".m4a", ".aac", ".opus", ".ogg", ".webm"}
MOBILE_NAME_HINTS = ("whatsapp", "vid_", "pxl_", "img_", "mobile", "phone", "aac_stress")


def classify_slice(file_path: Path, base_label: str) -> str:
    """Break real files into clean_real vs mobile_real, and keep fake files as fake."""
    if base_label in {"clean_real", "mobile_real", "real_aac_stress", "fake"}:
        return base_label
    if base_label == "real":
        ext = file_path.suffix.lower()
        lower_name = file_path.name.lower()
        if ext in MOBILE_EXTENSIONS or any(h in lower_name for h in MOBILE_NAME_HINTS):
            return "mobile_real"
        return "clean_real"
    return base_label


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


def summarize_calibration(
    rows: list[dict[str, Any]],
    cutoff: float = 0.65,
    thresholds: tuple[float, ...] = (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
) -> dict[str, Any]:
    """Compute overall + slice-level (clean_real, mobile_real, per-fake) stats and ROC-AUC."""

    def _slice_of(row: dict[str, Any]) -> str:
        if row.get("slice"):
            return str(row["slice"])
        return classify_slice(Path(row["filename"]), str(row["label"]))

    clean_real_scores: list[float] = []
    mobile_real_scores: list[float] = []
    aac_real_scores: list[float] = []
    fake_rows: list[dict[str, Any]] = []

    for r in rows:
        score = r.get("aasist_score")
        if score is None:
            continue
        sl = _slice_of(r)
        if sl == "clean_real":
            clean_real_scores.append(float(score))
        elif sl == "mobile_real":
            mobile_real_scores.append(float(score))
        elif sl == "real_aac_stress":
            aac_real_scores.append(float(score))
        elif sl == "fake":
            fake_rows.append(r)

    all_real_scores = clean_real_scores + mobile_real_scores
    fake_scores = [float(r["aasist_score"]) for r in fake_rows]

    real_stats = _stats(all_real_scores)
    clean_real_stats = _stats(clean_real_scores)
    mobile_real_stats = _stats(mobile_real_scores)
    fake_stats = _stats(fake_scores)
    aac_stats = _stats(aac_real_scores)

    def _rate_above(vals: list[float], th: float) -> float | None:
        return round(sum(1 for s in vals if s > th) / len(vals), 4) if vals else None

    per_fake = sorted(
        [
            {
                "filename": r["filename"],
                "aasist_score": r["aasist_score"],
                "logit_diff": r.get("logit_diff"),
                "flagged_at_cutoff": bool(float(r["aasist_score"]) > cutoff),
                "audio_codec": r.get("audio_codec"),
                "sample_rate": r.get("sample_rate"),
            }
            for r in fake_rows
        ],
        key=lambda x: float(x["aasist_score"]),
        reverse=True,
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
    sep_clean_median = (
        round(fake_stats["median"] - clean_real_stats["median"], 4)
        if fake_stats["median"] is not None and clean_real_stats["median"] is not None
        else None
    )

    sweep: list[dict[str, Any]] = []
    best_th: dict[str, Any] | None = None
    for th in thresholds:
        fpr = _rate_above(all_real_scores, th)
        fpr_clean = _rate_above(clean_real_scores, th)
        fpr_mobile = _rate_above(mobile_real_scores, th)
        tpr = _rate_above(fake_scores, th)
        bal_acc = (
            round(0.5 * (tpr + (1.0 - fpr)), 4)
            if tpr is not None and fpr is not None
            else None
        )
        entry = {
            "threshold": th,
            "tpr": tpr,
            "fpr": fpr,
            "fpr_clean_real": fpr_clean,
            "fpr_mobile_real": fpr_mobile,
            "balanced_accuracy": bal_acc,
        }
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
        "clean_real": clean_real_stats,
        "mobile_real": mobile_real_stats,
        "fake": fake_stats,
        "real_aac_stress": aac_stats if aac_real_scores else None,
        "separation_gap_median": sep_median,
        "separation_gap_mean": sep_mean,
        "separation_gap_clean_real_median": sep_clean_median,
        "roc_auc": compute_roc_auc(all_real_scores, fake_scores),
        "roc_auc_clean_real_vs_fake": compute_roc_auc(clean_real_scores, fake_scores),
        "roc_auc_mobile_real_vs_fake": compute_roc_auc(mobile_real_scores, fake_scores),
        "fpr_at_cutoff": _rate_above(all_real_scores, cutoff),
        "fpr_clean_real_at_cutoff": _rate_above(clean_real_scores, cutoff),
        "fpr_mobile_real_at_cutoff": _rate_above(mobile_real_scores, cutoff),
        "tpr_at_cutoff": _rate_above(fake_scores, cutoff),
        "per_fake": per_fake,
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
    # strict=True guarantees zero silent layer mismatches against AASIST_MODEL_CONFIG
    model.load_state_dict(state, strict=True)
    model.to("cpu")
    model.eval()
    return model


def _probe_audio_metadata(file_path: Path, ffprobe_bin: str | None) -> dict[str, Any]:
    if not ffprobe_bin:
        return {}
    try:
        raw = run_ffprobe(file_path, ffprobe_bin=ffprobe_bin, timeout_sec=15)
        media = parse_ffprobe_metadata(raw, include_raw=False)
        aud = media.audio_streams[0] if media.audio_streams else None
        return {
            "container_format": media.format_name,
            "duration_sec": media.duration_sec,
            "audio_codec": aud.codec_name if aud else None,
            "sample_rate": aud.sample_rate if aud else None,
            "channels": aud.channels if aud else None,
            "audio_bit_rate": aud.bit_rate if aud else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ffprobe_error": str(exc)}


def _score_file_cpu(
    file_path: Path,
    label: str,
    model: Any,
    ffmpeg_bin: str,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    import torch

    slice_name = classify_slice(file_path, label)
    meta = _probe_audio_metadata(file_path, ffprobe_bin)

    pcm = _extract_mono_pcm(file_path, ffmpeg_bin, sample_rate=16000)
    if pcm is None or len(pcm) < 1600:
        return {
            "filename": file_path.name,
            "label": label,
            "slice": slice_name,
            "aasist_score": None,
            "logit_diff": None,
            "active_windows": 0,
            **meta,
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
        "slice": slice_name,
        "aasist_score": round(float(np.median(spoof_probs)), 4),
        "mean_score": round(float(np.mean(spoof_probs)), 4),
        "logit_diff": round(float(np.median(logit_diffs)), 4),
        "active_windows": stats["active_windows"],
        "total_windows": stats["total_windows"],
        "peak_abs_before_norm": stats["peak_abs_before_norm"],
        "rms_mean": stats["rms_mean"],
        **meta,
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
    print("\n### Per-File AASIST Local CPU Scores (with ffprobe Audio Metadata)")
    print("| filename | slice | codec | sr | bps | aasist_score | logit_diff | flag@cutoff |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    for r in rows:
        score = r.get("aasist_score")
        ld = r.get("logit_diff")
        score_s = f"{score:.4f}" if isinstance(score, float) else "ERR"
        ld_s = f"{ld:+.3f}" if isinstance(ld, float) else "—"
        flagged = "FLAGGED" if isinstance(score, float) and score > cutoff else "pass"
        print(
            f"| {r['filename']} | {r.get('slice', r['label'])} | "
            f"{r.get('audio_codec') or '—'} | {r.get('sample_rate') or '—'} | "
            f"{r.get('audio_bit_rate') or '—'} | {score_s} | {ld_s} | {flagged} |"
        )

    print("\n### Slice Summary Stats")
    for key, title in (
        ("clean_real", "Clean Real (FLAC/WAV)"),
        ("mobile_real", "Mobile / WhatsApp Real"),
        ("real", "All Real Combined"),
        ("fake", "Fake Audio (All)"),
    ):
        st = summary[key]
        if st["count"]:
            print(
                f"- **{title} ({st['count']}):** mean={st['mean']}, median={st['median']}, "
                f"range=[{st['min']}, {st['max']}]"
            )
    if summary.get("real_aac_stress"):
        s = summary["real_aac_stress"]
        print(
            f"- **Real 48kHz AAC Stress ({s['count']}):** mean={s['mean']}, median={s['median']}, "
            f"range=[{s['min']}, {s['max']}]"
        )
    print(f"- **ROC-AUC (overall):** {summary['roc_auc']}")
    print(f"- **ROC-AUC (clean_real vs fake):** {summary['roc_auc_clean_real_vs_fake']}")
    print(f"- **ROC-AUC (mobile_real vs fake):** {summary['roc_auc_mobile_real_vs_fake']}")
    print(
        f"- **At cutoff ({cutoff:.2f}):** TPR(fake)={summary['tpr_at_cutoff']}, "
        f"FPR(clean_real)={summary['fpr_clean_real_at_cutoff']}, "
        f"FPR(mobile_real)={summary['fpr_mobile_real_at_cutoff']}"
    )

    print("\n### Per-Fake Ranking (Highest -> Lowest)")
    for item in summary["per_fake"]:
        tag = "CAUGHT" if item["flagged_at_cutoff"] else "MISSED"
        print(
            f"  - {item['filename']}: score={item['aasist_score']:.4f} "
            f"(codec={item['audio_codec']}, sr={item['sample_rate']}) [{tag}]"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local CPU-only AASIST calibration batch scorer.")
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration",
        help="Directory containing fake_audio/ and real_audio/ (and optional clean_real/ mobile_real/)",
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
        help="Also transcode clean real_audio clips to 48 kHz 96 kbps AAC to measure mobile codec shift",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs" / "aasist_calibration_report.json",
        help="Path to write JSON calibration report",
    )
    args = parser.parse_args(argv)

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg was not found on PATH. Install FFmpeg first.")

    ckpt = args.checkpoint or (args.refs_dir / "aasist" / "models" / "weights" / "AASIST.pth")

    def _collect(folder: Path) -> list[Path]:
        if not folder.is_dir():
            return []
        return sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )

    fake_files = _collect(args.calibration_dir / "fake_audio")
    real_files = _collect(args.calibration_dir / "real_audio")
    clean_real_files = _collect(args.calibration_dir / "clean_real")
    mobile_real_files = _collect(args.calibration_dir / "mobile_real")

    if not any((fake_files, real_files, clean_real_files, mobile_real_files)):
        raise FileNotFoundError(f"No audio files found under {args.calibration_dir}.")

    print(f"Loading AASIST (strict=True) on local CPU from {ckpt} ...")
    model = _load_aasist_cpu(args.refs_dir, ckpt)

    rows: list[dict[str, Any]] = []
    for f in clean_real_files:
        rows.append(_score_file_cpu(f, "clean_real", model, ffmpeg_bin, ffprobe_bin))
    for f in mobile_real_files:
        rows.append(_score_file_cpu(f, "mobile_real", model, ffmpeg_bin, ffprobe_bin))
    for f in real_files:
        rows.append(_score_file_cpu(f, "real", model, ffmpeg_bin, ffprobe_bin))
    for f in fake_files:
        rows.append(_score_file_cpu(f, "fake", model, ffmpeg_bin, ffprobe_bin))

    if args.aac_stress:
        clean_sources = clean_real_files + [
            f for f in real_files if classify_slice(f, "real") == "clean_real"
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for f in clean_sources:
                aac_copy = Path(tmpdir) / f"{f.stem}_48k_aac.m4a"
                _transcode_aac_48k(f, aac_copy, ffmpeg_bin)
                rows.append(_score_file_cpu(aac_copy, "real_aac_stress", model, ffmpeg_bin, ffprobe_bin))

    summary = summarize_calibration(rows, cutoff=args.cutoff)
    _print_report(rows, summary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt),
        "strict_weight_load": True,
        "calibration_dir": str(args.calibration_dir),
        "summary": summary,
        "files": rows,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
