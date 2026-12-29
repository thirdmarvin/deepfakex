#!/usr/bin/env python3
"""Offline audio ensemble evaluator on outputs/runs/hf_audio_benchmark_report.json.

Zero model inference / zero Modal calls. Sweeps weighted blends and bonafide-gated
XLSR-SLS ensembles (using gpu_worker.adapters.combine_voice_ensemble) to find
configurations that lift fake recall past 0.70 while preserving 0.00 mobile/clean/stress FPR.

Usage (PowerShell in C:\\deepfakex):
    python scripts/evaluate_audio_ensemble.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_hf_audio_local import summarize_model_benchmark  # noqa: E402
from gpu_worker.adapters import combine_voice_ensemble  # noqa: E402

PRIMARY_MODEL_DEFAULT = "garystafford/wav2vec2-deepfake-voice-detector"
SECONDARY_MODEL_DEFAULT = "SpeechAntiSpoofingBenchmarks/XLSR-SLS"


def evaluate_ensemble_grid(
    report: dict[str, Any],
    primary_model: str = PRIMARY_MODEL_DEFAULT,
    secondary_model: str = SECONDARY_MODEL_DEFAULT,
    cutoff: float = 0.65,
) -> list[dict[str, Any]]:
    """Sweep primary-only, weighted, and bonafide-gated ensembles from a saved HF benchmark JSON."""
    per_model = report.get("per_model_files") or {}
    primary_rows = per_model.get(primary_model) or []
    secondary_rows = per_model.get(secondary_model) or []

    sec_lookup = {
        (r["filename"], r["slice"]): r.get("fake_score")
        for r in secondary_rows
        if r.get("fake_score") is not None
    }

    configs: list[tuple[str, str, float, float]] = [
        ("primary_only", "primary_only", 1.0, 0.0),
    ]
    for w in (0.50, 0.60, 0.65, 0.70, 0.80):
        configs.append((f"weighted(w={w:.2f})", "weighted", w, 0.0))
    for gate in (0.10, 0.15, 0.20, 0.25, 0.35):
        for w in (0.35, 0.50, 0.65):
            configs.append((f"bonafide_gated(gate={gate:.2f},w={w:.2f})", "bonafide_gated", w, gate))

    results: list[dict[str, Any]] = []
    for label, mode, weight, gate in configs:
        fused_rows: list[dict[str, Any]] = []
        for r in primary_rows:
            p1 = r.get("fake_score")
            if p1 is None:
                continue
            p2 = sec_lookup.get((r["filename"], r["slice"]))
            score, _ = combine_voice_ensemble(
                primary_prob=float(p1),
                secondary_prob=float(p2) if p2 is not None else None,
                mode=mode,
                primary_weight=weight,
                bonafide_gate=gate,
            )
            fused_rows.append(
                {
                    "filename": r["filename"],
                    "slice": r["slice"],
                    "fake_score": score,
                    "latency_ms": r.get("latency_ms"),
                }
            )
        summary = summarize_model_benchmark(label, fused_rows, cutoff=cutoff)
        results.append(summary)

    # Sort by: 0.00 mobile FPR first, then 0.00 clean/stress FPR, highest TPR, highest AUC, lowest mobile mean
    results.sort(
        key=lambda s: (
            (s["fpr_at_cutoff"]["mobile_real"] or 0.0) > 0.0,
            (s["fpr_at_cutoff"]["clean_real"] or 0.0) > 0.0,
            (s["fpr_at_cutoff"]["stress_real"] or 0.0) > 0.0,
            -(s["tpr_fake_at_cutoff"] or 0.0),
            -(s["roc_auc"]["overall_real_vs_fake"] or 0.0),
            (s["stats"]["mobile_real"]["mean"] or 0.0),
        )
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline audio ensemble evaluator.")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs" / "hf_audio_benchmark_report.json",
    )
    parser.add_argument("--primary", default=PRIMARY_MODEL_DEFAULT)
    parser.add_argument("--secondary", default=SECONDARY_MODEL_DEFAULT)
    parser.add_argument("--cutoff", type=float, default=0.65)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)

    if not args.report.is_file():
        raise FileNotFoundError(
            f"Benchmark report not found at {args.report}. "
            "Run scripts/benchmark_hf_audio_local.py first."
        )

    report = json.loads(args.report.read_text(encoding="utf-8"))
    ranked = evaluate_ensemble_grid(
        report,
        primary_model=args.primary,
        secondary_model=args.secondary,
        cutoff=args.cutoff,
    )

    print(f"\n### Top Offline Audio Ensembles (cutoff={args.cutoff:.2f}, ranked for 0.00 mobile FPR -> max TPR)")
    print("| strategy | AUC(all) | AUC(clean) | AUC(mobile) | TPR(fake) | FPR(clean) | FPR(mobile) | FPR(stress) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in ranked[: args.top]:
        auc = s["roc_auc"]
        fpr = s["fpr_at_cutoff"]
        print(
            f"| {s['model_id']} | {auc['overall_real_vs_fake']} | "
            f"{auc['clean_real_vs_fake']} | {auc['mobile_real_vs_fake']} | "
            f"{s['tpr_fake_at_cutoff']} | {fpr['clean_real']} | "
            f"{fpr['mobile_real']} | {fpr['stress_real']} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
