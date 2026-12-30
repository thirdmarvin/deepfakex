#!/usr/bin/env python3
"""Evaluate DeepfakeX calibration metrics from modal_infer_resume_log.csv and validation CSVs.

Computes:
- Pre-flight integrity check (expected vs valid counts, missing/failed/clobbered clips,
  zero HunterShield / DeepFake-Eval-2024 leakage).
- `video_face`, `audio_spectrogram`, and `fused` ROC-AUC, TPR@0.65, FPR@0.65,
  score distributions (mean/median/min/max), and inconclusive-band rates.
- Per-generator breakdown (using manifest `generator` column when present, or
  path/filename heuristics when flattened).
- Hardest outliers (highest-scoring reals and lowest-scoring fakes).

Writes JSON report to `outputs/runs/calibration_metrics_report.json` (and prints
a concise markdown-ready summary table).

Usage:
    python scripts/evaluate_calibration_metrics.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from deepfakex.calibration import BASE_SIGNAL_WEIGHTS, calibrate_verdict  # noqa: E402
from deepfakex.schemas import DetectorSignal, ProvenanceSummary  # noqa: E402
from validate_calibration_45 import is_excluded_path, normalize_label  # noqa: E402

DEFAULT_RESUME_LOG = REPO_ROOT / "outputs" / "runs" / "modal_infer_resume_log.csv"
DEFAULT_VALIDATION_CSVS = [
    REPO_ROOT / "outputs" / "runs" / "fake_45_validation.csv",
    REPO_ROOT / "outputs" / "runs" / "real_50_validation.csv",
]
DEFAULT_MANIFEST_CSVS = [
    REPO_ROOT / "outputs" / "runs" / "fake_45_manifest.csv",
    REPO_ROOT / "outputs" / "runs" / "real_50_manifest.csv",
]
DEFAULT_OUT_JSON = REPO_ROOT / "outputs" / "runs" / "calibration_metrics_report.json"

KNOWN_GENERATOR_PATTERNS: tuple[tuple[str, str], ...] = (
    ("deepfakedetection", "FF++_DeepFakeDetection"),
    ("deepfakes", "FF++_Deepfakes"),
    ("face2face", "FF++_Face2Face"),
    ("faceswap", "FF++_FaceSwap"),
    ("neuraltextures", "FF++_NeuralTextures"),
    ("faceshifter", "FF++_FaceShifter"),
    ("original", "FF++_Original"),
    ("unidatapro", "UniDataPro"),
    ("whatsapp", "WhatsApp_Real"),
    ("elevenlabs", "ElevenLabs"),
    ("respeecher", "Respeecher"),
    ("wav2lip", "Wav2Lip"),
    ("liveportrait", "LivePortrait"),
    ("heygen", "HeyGen"),
    ("sadtalker", "SadTalker"),
)


def _safe_float(val: Any) -> float | None:
    if val is None or val == "" or str(val).strip().lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_bool(val: Any) -> bool:
    return str(val).strip().lower() in {"true", "1", "yes", "y"}


def compute_roc_auc(real_scores: list[float], fake_scores: list[float]) -> float | None:
    """Exact rank-based ROC-AUC (Mann-Whitney U) with tie handling. Returns None if either class is empty."""
    if not real_scores or not fake_scores:
        return None
    wins = 0.0
    for f in fake_scores:
        for r in real_scores:
            if f > r:
                wins += 1.0
            elif f == r:
                wins += 0.5
    return round(wins / (len(real_scores) * len(fake_scores)), 4)


def _summarize_scores(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def load_manifest_metadata(manifest_csvs: list[Path]) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Load optional manifest CSVs keyed by normalized relative path / filename and sha256."""
    by_name: dict[str, dict[str, str]] = {}
    by_sha: dict[str, dict[str, str]] = {}
    for path in manifest_csvs:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                lowered = {k.strip().lower(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k}
                meta = {
                    "label": normalize_label(lowered.get("label")),
                    "source": lowered.get("source", ""),
                    "generator": lowered.get("generator", ""),
                    "notes": lowered.get("notes", ""),
                }
                sha = lowered.get("sha256", "").lower()
                if sha:
                    by_sha[sha] = meta
                for col in ("relative_path", "filename", "path", "file"):
                    val = lowered.get(col, "")
                    if val:
                        norm = val.replace("\\", "/").lstrip("./").lower()
                        by_name[norm] = meta
                        by_name[Path(norm).name.lower()] = meta
    return by_name, by_sha


def infer_generator(
    filename: str,
    relative_path: str,
    label: str,
    manifest_meta: dict[str, str] | None = None,
) -> str:
    """Resolve generator/source tag from manifest first, then path/filename patterns."""
    if manifest_meta:
        gen = (manifest_meta.get("generator") or "").strip()
        if gen:
            return gen
        src = (manifest_meta.get("source") or "").strip()
        if src:
            return src

    combined = f"{relative_path}/{filename}".lower().replace("\\", "/")
    for token, canonical in KNOWN_GENERATOR_PATTERNS:
        if token in combined:
            return canonical

    # Check if nested in a subfolder under the bucket
    rel = Path(relative_path.replace("\\", "/"))
    if len(rel.parts) >= 2:
        parent = rel.parent.name.strip()
        if parent and parent.lower() not in {".", "real", "fake", "fake_45", "real_50"}:
            return parent

    return "unspecified_fake" if label == "fake" else "unspecified_real" if label == "real" else "unspecified"


def compute_fused_score_from_json(output_json_path: Path | None) -> tuple[float | None, str | None]:
    """Compute production calibrated fused_fake_probability and verdict label from saved Modal /infer JSON."""
    if output_json_path is None or not output_json_path.is_file() or output_json_path.stat().st_size == 0:
        return None, None
    try:
        payload = json.loads(output_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None

    raw_signals = payload.get("signals")
    if not isinstance(raw_signals, list) or not raw_signals:
        return None, None

    parsed_signals: list[DetectorSignal] = []
    for item in raw_signals:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        try:
            parsed_signals.append(DetectorSignal(**item))
        except Exception:
            continue

    if not parsed_signals:
        return None, None

    provenance = ProvenanceSummary(status="missing")
    verdict = calibrate_verdict(provenance=provenance, signals=parsed_signals)
    return verdict.calibration.fused_fake_probability, verdict.label


def compute_fused_fallback(
    video_face: float | None,
    audio_spectrogram: float | None,
    lip_sync: float | None,
) -> float | None:
    """Weighted average fallback when raw output_json is unavailable on disk."""
    weighted = 0.0
    total_w = 0.0
    if video_face is not None:
        w = BASE_SIGNAL_WEIGHTS["video_face"] * 0.85
        weighted += video_face * w
        total_w += w
    if audio_spectrogram is not None:
        w = BASE_SIGNAL_WEIGHTS["audio_spectrogram"] * 0.85
        weighted += audio_spectrogram * w
        total_w += w
    if lip_sync is not None and lip_sync != 0.5:
        w = BASE_SIGNAL_WEIGHTS["lip_sync"] * 0.50
        weighted += lip_sync * w
        total_w += w
    if total_w <= 0.0:
        return None
    return round(weighted / total_w, 4)


def compute_threshold_sweep(
    real_scores: list[float],
    fake_scores: list[float],
    step: float = 0.01,
    min_cutoff: float = 0.20,
    max_cutoff: float = 0.80,
) -> dict[str, Any]:
    """Sweep candidate cutoffs to find Youden's J, best F1, and target-FPR operating points."""
    if not real_scores or not fake_scores:
        return {
            "best_youden_j": None,
            "best_f1": None,
            "max_tpr_at_fpr_0": None,
            "max_tpr_at_fpr_le_05": None,
            "grid": [],
        }

    n_real = len(real_scores)
    n_fake = len(fake_scores)
    cutoffs: list[float] = []
    cur = min_cutoff
    while cur <= max_cutoff + 1e-9:
        cutoffs.append(round(cur, 4))
        cur += step

    grid: list[dict[str, float]] = []
    for c in cutoffs:
        tp = sum(1 for x in fake_scores if x >= c)
        fp = sum(1 for x in real_scores if x >= c)
        fn = n_fake - tp
        tpr = tp / n_fake
        fpr = fp / n_real
        youden_j = tpr - fpr
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0
        grid.append(
            {
                "cutoff": c,
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
                "youden_j": round(youden_j, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    best_youden = max(grid, key=lambda r: (r["youden_j"], -r["fpr"], r["tpr"]))
    best_f1 = max(grid, key=lambda r: (r["f1"], -r["fpr"], r["tpr"]))
    fpr0 = [r for r in grid if r["fpr"] == 0.0]
    fpr05 = [r for r in grid if r["fpr"] <= 0.05]
    best_fpr0 = max(fpr0, key=lambda r: (r["tpr"], -r["cutoff"])) if fpr0 else None
    best_fpr05 = max(fpr05, key=lambda r: (r["tpr"], -r["fpr"], -r["cutoff"])) if fpr05 else None

    return {
        "best_youden_j": best_youden,
        "best_f1": best_f1,
        "max_tpr_at_fpr_0": best_fpr0,
        "max_tpr_at_fpr_le_05": best_fpr05,
        "grid": [r for r in grid if round(r["cutoff"] * 100) % 5 == 0],
    }


def compute_score_histogram(
    real_scores: list[float],
    fake_scores: list[float],
    bin_width: float = 0.05,
) -> list[dict[str, Any]]:
    """Build 0.05-wide score histogram bins across [0.00, 1.00] for real vs fake."""
    n_bins = int(round(1.0 / bin_width))
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo = round(i * bin_width, 4)
        hi = round((i + 1) * bin_width, 4)
        if i == n_bins - 1:
            rc = sum(1 for x in real_scores if lo <= x <= hi)
            fc = sum(1 for x in fake_scores if lo <= x <= hi)
        else:
            rc = sum(1 for x in real_scores if lo <= x < hi)
            fc = sum(1 for x in fake_scores if lo <= x < hi)
        if rc > 0 or fc > 0:
            bins.append({"range": f"[{lo:.2f}, {hi:.2f})", "real": rc, "fake": fc})
    return bins


def compute_modality_metrics(
    records: list[dict[str, Any]],
    score_key: str,
    cutoff: float = 0.65,
    inconclusive_low: float = 0.35,
    inconclusive_high: float = 0.65,
) -> dict[str, Any]:
    """Compute ROC-AUC, TPR@cutoff, FPR@cutoff, threshold sweep, histogram, and distributions."""
    real_vals = [float(r[score_key]) for r in records if r["label"] == "real" and r.get(score_key) is not None]
    fake_vals = [float(r[score_key]) for r in records if r["label"] == "fake" and r.get(score_key) is not None]

    tpr = round(sum(1 for x in fake_vals if x >= cutoff) / len(fake_vals), 4) if fake_vals else None
    fpr = round(sum(1 for x in real_vals if x >= cutoff) / len(real_vals), 4) if real_vals else None
    inc_real = (
        round(sum(1 for x in real_vals if inconclusive_low <= x < inconclusive_high) / len(real_vals), 4)
        if real_vals
        else None
    )
    inc_fake = (
        round(sum(1 for x in fake_vals if inconclusive_low <= x < inconclusive_high) / len(fake_vals), 4)
        if fake_vals
        else None
    )

    return {
        "cutoff": cutoff,
        "roc_auc": compute_roc_auc(real_vals, fake_vals),
        "tpr_at_cutoff": tpr,
        "fpr_at_cutoff": fpr,
        "inconclusive_rate_real": inc_real,
        "inconclusive_rate_fake": inc_fake,
        "real_stats": _summarize_scores(real_vals),
        "fake_stats": _summarize_scores(fake_vals),
        "threshold_sweep": compute_threshold_sweep(real_vals, fake_vals),
        "histogram": compute_score_histogram(real_vals, fake_vals),
    }


def evaluate_calibration(
    resume_log_csv: Path,
    validation_csvs: list[Path],
    manifest_csvs: list[Path] | None = None,
    cutoff: float = 0.65,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate modal_infer_resume_log.csv joined with validation CSVs and manifests."""
    manifest_by_name, manifest_by_sha = load_manifest_metadata(manifest_csvs or [])

    # 1. Load validation CSVs for integrity checks and ground-truth metadata
    validation_rows_by_key: dict[tuple[str, str], dict[str, str]] = {}
    validation_rows_by_sha: dict[str, dict[str, str]] = {}
    validation_summary: dict[str, Any] = {
        "csvs_loaded": [],
        "total_validation_rows": 0,
        "valid_for_infer_total": 0,
        "duplicates_flagged": 0,
        "unreadable_flagged": 0,
        "excluded_guard_violations": 0,
        "invalid_validation_clips": [],
        "by_csv": {},
    }

    for vcsv in validation_csvs:
        if not vcsv.is_file():
            validation_summary["by_csv"][vcsv.name] = {"exists": False, "rows": 0, "valid_for_infer": 0}
            continue
        validation_summary["csvs_loaded"].append(str(vcsv))
        rows_in_file = 0
        valid_in_file = 0
        dups_in_file = 0
        unreadable_in_file = 0
        with vcsv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rows_in_file += 1
                rel = (row.get("relative_path") or row.get("filename") or "").strip()
                abs_p = (row.get("abs_path") or "").strip()
                if is_excluded_path(Path(abs_p or rel)):
                    validation_summary["excluded_guard_violations"] += 1
                is_valid = _parse_bool(row.get("valid_for_infer"))
                if is_valid:
                    valid_in_file += 1
                else:
                    validation_summary["invalid_validation_clips"].append(
                        {
                            "csv": vcsv.name,
                            "filename": (row.get("filename") or rel).strip(),
                            "is_duplicate": _parse_bool(row.get("is_duplicate")),
                            "duplicate_of": (row.get("duplicate_of") or "").strip(),
                            "frames_readable": _parse_bool(row.get("frames_readable")),
                            "reason": (row.get("reason") or "").strip(),
                        }
                    )
                if _parse_bool(row.get("is_duplicate")):
                    dups_in_file += 1
                if not _parse_bool(row.get("frames_readable")):
                    unreadable_in_file += 1

                sha = (row.get("sha256") or "").strip().lower()
                fn = (row.get("filename") or "").strip()
                if sha:
                    validation_rows_by_sha[sha] = row
                if fn:
                    validation_rows_by_key[(vcsv.stem.lower(), fn.lower())] = row

        validation_summary["total_validation_rows"] += rows_in_file
        validation_summary["valid_for_infer_total"] += valid_in_file
        validation_summary["duplicates_flagged"] += dups_in_file
        validation_summary["unreadable_flagged"] += unreadable_in_file
        validation_summary["by_csv"][vcsv.name] = {
            "exists": True,
            "rows": rows_in_file,
            "valid_for_infer": valid_in_file,
            "duplicates": dups_in_file,
            "unreadable": unreadable_in_file,
        }

    # 2. Load modal_infer_resume_log.csv
    records: list[dict[str, Any]] = []
    seen_log_shas: set[str] = set()
    failed_clips: list[dict[str, str]] = []
    resume_log_found = resume_log_csv.is_file()

    if resume_log_found:
        with resume_log_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                status = (row.get("status") or "").strip().lower()
                filename = (row.get("filename") or "").strip()
                rel_path = (row.get("relative_path") or filename).strip()
                sha = (row.get("sha256") or "").strip().lower()
                bucket = (row.get("bucket") or "").strip().lower()
                output_json_raw = (row.get("output_json") or "").strip()
                output_json_path = Path(output_json_raw) if output_json_raw else None

                if sha:
                    seen_log_shas.add(sha)

                if status not in {"ok", "skipped_existing"}:
                    failed_clips.append(
                        {
                            "bucket": bucket,
                            "filename": filename,
                            "status": status,
                            "error": (row.get("error") or "").strip(),
                        }
                    )
                    continue

                # Resolve label from resume log -> validation CSV -> manifest -> bucket
                vrow = validation_rows_by_sha.get(sha)
                mmeta = (
                    manifest_by_sha.get(sha)
                    or manifest_by_name.get(rel_path.replace("\\", "/").lower())
                    or manifest_by_name.get(filename.lower())
                )
                label = normalize_label(row.get("label"))
                if label == "unknown" and vrow:
                    label = normalize_label(vrow.get("label"))
                if label == "unknown" and mmeta:
                    label = mmeta.get("label", "unknown")
                if label == "unknown" and bucket in {"real", "fake"}:
                    label = bucket

                vf = _safe_float(row.get("video_face"))
                au = _safe_float(row.get("audio_spectrogram"))
                ls = _safe_float(row.get("lip_sync"))

                fused_prob, verdict_label = compute_fused_score_from_json(output_json_path)
                if fused_prob is None:
                    fused_prob = compute_fused_fallback(vf, au, ls)

                generator = infer_generator(filename, rel_path, label, mmeta)

                records.append(
                    {
                        "bucket": bucket,
                        "filename": filename,
                        "relative_path": rel_path,
                        "sha256": sha,
                        "label": label,
                        "generator": generator,
                        "status": status,
                        "video_face": vf,
                        "audio_spectrogram": au,
                        "lip_sync": ls,
                        "fused": fused_prob,
                        "verdict_label": verdict_label,
                        "output_json": output_json_raw,
                    }
                )

    # Identify valid_for_infer clips from validation CSVs missing from resume log
    missing_from_log: list[str] = []
    for sha, vrow in validation_rows_by_sha.items():
        if _parse_bool(vrow.get("valid_for_infer")) and sha not in seen_log_shas:
            missing_from_log.append(vrow.get("filename") or vrow.get("relative_path") or sha[:12])

    # 3. Compute modality metrics
    metrics = {
        "video_face": compute_modality_metrics(records, "video_face", cutoff=cutoff),
        "audio_spectrogram": compute_modality_metrics(records, "audio_spectrogram", cutoff=cutoff),
        "fused": compute_modality_metrics(records, "fused", cutoff=cutoff),
    }

    # 4. Per-generator breakdown
    by_gen: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_gen[(rec["label"], rec["generator"])].append(rec)

    per_generator: list[dict[str, Any]] = []
    for (lbl, gen), items in sorted(by_gen.items()):
        vf_vals = [float(x["video_face"]) for x in items if x["video_face"] is not None]
        au_vals = [float(x["audio_spectrogram"]) for x in items if x["audio_spectrogram"] is not None]
        fu_vals = [float(x["fused"]) for x in items if x["fused"] is not None]
        rate_label = "tpr_at_cutoff" if lbl == "fake" else "fpr_at_cutoff"
        per_generator.append(
            {
                "label": lbl,
                "generator": gen,
                "count": len(items),
                "video_face_mean": round(statistics.mean(vf_vals), 4) if vf_vals else None,
                "video_face_median": round(statistics.median(vf_vals), 4) if vf_vals else None,
                f"video_face_{rate_label}": (
                    round(sum(1 for v in vf_vals if v >= cutoff) / len(vf_vals), 4) if vf_vals else None
                ),
                "audio_mean": round(statistics.mean(au_vals), 4) if au_vals else None,
                "fused_mean": round(statistics.mean(fu_vals), 4) if fu_vals else None,
                f"fused_{rate_label}": (
                    round(sum(1 for v in fu_vals if v >= cutoff) / len(fu_vals), 4) if fu_vals else None
                ),
            }
        )

    # 5. Hardest edge cases (top 5 highest reals, bottom 5 lowest fakes)
    real_vf = sorted(
        [r for r in records if r["label"] == "real" and r["video_face"] is not None],
        key=lambda r: float(r["video_face"]),
        reverse=True,
    )[:5]
    fake_vf = sorted(
        [r for r in records if r["label"] == "fake" and r["video_face"] is not None],
        key=lambda r: float(r["video_face"]),
    )[:5]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff": cutoff,
        "resume_log_csv": str(resume_log_csv),
        "resume_log_found": resume_log_found,
        "scored_clips_total": len(records),
        "scored_real": sum(1 for r in records if r["label"] == "real"),
        "scored_fake": sum(1 for r in records if r["label"] == "fake"),
        "scored_unknown": sum(1 for r in records if r["label"] == "unknown"),
        "integrity": {
            **validation_summary,
            "failed_in_resume_log": len(failed_clips),
            "failed_clips": failed_clips,
            "missing_from_resume_log_count": len(missing_from_log),
            "missing_from_resume_log": missing_from_log[:20],
        },
        "metrics": metrics,
        "per_generator": per_generator,
        "outliers": {
            "highest_real_video_face": [
                {
                    "filename": r["filename"],
                    "generator": r["generator"],
                    "video_face": r["video_face"],
                    "audio_spectrogram": r["audio_spectrogram"],
                    "fused": r["fused"],
                }
                for r in real_vf
            ],
            "lowest_fake_video_face": [
                {
                    "filename": r["filename"],
                    "generator": r["generator"],
                    "video_face": r["video_face"],
                    "audio_spectrogram": r["audio_spectrogram"],
                    "fused": r["fused"],
                }
                for r in fake_vf
            ],
        },
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _fmt(val: Any) -> str:
    return "n/a" if val is None else f"{val:.4f}" if isinstance(val, float) else str(val)


def print_report(report: dict[str, Any]) -> None:
    """Print concise Markdown-friendly calibration metrics report."""
    integ = report["integrity"]
    cutoff = report["cutoff"]
    print("=== DeepfakeX Calibration Metrics Report ===")
    print(f"Resume log      : {report['resume_log_csv']} (found={report['resume_log_found']})")
    print(
        f"Validation CSVs : valid_for_infer={integ['valid_for_infer_total']} | "
        f"duplicates={integ['duplicates_flagged']} | unreadable={integ['unreadable_flagged']} | "
        f"excluded_guard_violations={integ['excluded_guard_violations']}"
    )
    print(
        f"Scored clips    : total={report['scored_clips_total']} "
        f"(real={report['scored_real']}, fake={report['scored_fake']}, unknown={report['scored_unknown']})"
    )
    print(
        f"Coverage gaps   : missing_from_log={integ['missing_from_resume_log_count']} | "
        f"failed={integ['failed_in_resume_log']}"
    )

    print(f"\n### Modality Summary (cutoff={cutoff:.2f})")
    print("| Modality | n_real | n_fake | ROC-AUC | TPR@cutoff | FPR@cutoff | Real Mean | Fake Mean |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mod in ("video_face", "audio_spectrogram", "fused"):
        m = report["metrics"][mod]
        print(
            f"| {mod} | {m['real_stats']['n']} | {m['fake_stats']['n']} | "
            f"{_fmt(m['roc_auc'])} | {_fmt(m['tpr_at_cutoff'])} | {_fmt(m['fpr_at_cutoff'])} | "
            f"{_fmt(m['real_stats']['mean'])} | {_fmt(m['fake_stats']['mean'])} |"
        )

    if report["per_generator"]:
        print(f"\n### Per-Generator Breakdown (cutoff={cutoff:.2f})")
        print("| Label | Generator | n | Face Mean | Face Rate@cutoff | Audio Mean | Fused Mean | Fused Rate@cutoff |")
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for g in report["per_generator"]:
            rk = "tpr_at_cutoff" if g["label"] == "fake" else "fpr_at_cutoff"
            print(
                f"| {g['label']} | {g['generator']} | {g['count']} | "
                f"{_fmt(g['video_face_mean'])} | {_fmt(g.get(f'video_face_{rk}'))} | "
                f"{_fmt(g['audio_mean'])} | {_fmt(g['fused_mean'])} | {_fmt(g.get(f'fused_{rk}'))} |"
            )

    # Threshold calibration sweep summary (video_face & fused)
    print("\n### Threshold Calibration Sweep (0.20–0.80, step=0.01)")
    print("| Modality | Criterion | Cutoff | TPR | FPR | Youden J | F1 |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for mod in ("video_face", "fused"):
        sw = (report["metrics"][mod].get("threshold_sweep") or {})
        for label_name, key in (
            ("Best Youden J", "best_youden_j"),
            ("Best F1", "best_f1"),
            ("Max TPR @ FPR=0.00", "max_tpr_at_fpr_0"),
            ("Max TPR @ FPR<=0.05", "max_tpr_at_fpr_le_05"),
        ):
            pt = sw.get(key)
            if not pt:
                continue
            print(
                f"| {mod} | {label_name} | {pt['cutoff']:.2f} | "
                f"{pt['tpr']:.4f} | {pt['fpr']:.4f} | {pt['youden_j']:.4f} | {pt['f1']:.4f} |"
            )

    vf_hist = report["metrics"]["video_face"].get("histogram") or []
    if vf_hist:
        print("\n### video_face Score Histogram (0.05 bins)")
        print("| Bin | Real | Fake |")
        print("| :--- | ---: | ---: |")
        for b in vf_hist:
            print(f"| {b['range']} | {b['real']} | {b['fake']} |")

    invalid_clips = integ.get("invalid_validation_clips") or []
    missing_clips = integ.get("missing_from_resume_log") or []
    failed_clips = integ.get("failed_clips") or []
    if invalid_clips or missing_clips or failed_clips:
        print("\n### Filtered / Missing / Failed Clips")
        for c in invalid_clips:
            print(
                f"  [FILTERED] {c['csv']}: {c['filename']} "
                f"(dup={c['is_duplicate']}, frames_ok={c['frames_readable']}, reason={c['reason']})"
            )
        for fn in missing_clips:
            print(f"  [MISSING_FROM_LOG] {fn}")
        for c in failed_clips:
            print(f"  [FAILED] [{c['bucket']}] {c['filename']} ({c['status']}): {c['error']}")

    outliers = report.get("outliers") or {}
    hi_real = outliers.get("highest_real_video_face") or []
    lo_fake = outliers.get("lowest_fake_video_face") or []
    if hi_real or lo_fake:
        print("\n### Hardest Outliers (video_face)")
        if hi_real:
            print("  Highest-scoring Reals:")
            for r in hi_real:
                print(
                    f"    - {r['filename']} (gen={r['generator']}): "
                    f"face={_fmt(r['video_face'])}, audio={_fmt(r['audio_spectrogram'])}, fused={_fmt(r['fused'])}"
                )
        if lo_fake:
            print("  Lowest-scoring Fakes:")
            for r in lo_fake:
                print(
                    f"    - {r['filename']} (gen={r['generator']}): "
                    f"face={_fmt(r['video_face'])}, audio={_fmt(r['audio_spectrogram'])}, fused={_fmt(r['fused'])}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate DeepfakeX calibration metrics from modal_infer_resume_log.csv and validation CSVs."
    )
    parser.add_argument("--resume-log", type=Path, default=DEFAULT_RESUME_LOG)
    parser.add_argument(
        "--validation-csvs",
        nargs="+",
        type=Path,
        default=DEFAULT_VALIDATION_CSVS,
    )
    parser.add_argument(
        "--manifests",
        nargs="+",
        type=Path,
        default=DEFAULT_MANIFEST_CSVS,
    )
    parser.add_argument("--cutoff", type=float, default=0.65)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args(argv)

    report = evaluate_calibration(
        resume_log_csv=args.resume_log,
        validation_csvs=args.validation_csvs,
        manifest_csvs=args.manifests,
        cutoff=args.cutoff,
        out_json=args.out_json,
    )
    print_report(report)
    print(f"\nSaved full JSON report to: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
