"""Unit tests for the local CPU-only AASIST calibration summary & ROC-AUC helpers."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from calibrate_aasist_local import compute_roc_auc, summarize_calibration  # noqa: E402


def test_compute_roc_auc_perfect_and_overlap() -> None:
    assert compute_roc_auc([0.1, 0.2, 0.3], [0.8, 0.9]) == 1.0
    assert compute_roc_auc([0.5], [0.5]) == 0.5
    assert compute_roc_auc([], [0.9]) is None


def test_summarize_calibration_computes_stats_fpr_and_best_threshold() -> None:
    rows = [
        {"filename": "r1.flac", "label": "real", "aasist_score": 0.20},
        {"filename": "r2.flac", "label": "real", "aasist_score": 0.40},
        {"filename": "r3.flac", "label": "real", "aasist_score": 0.72},
        {"filename": "f1.wav", "label": "fake", "aasist_score": 0.88},
        {"filename": "f2.wav", "label": "fake", "aasist_score": 0.94},
        {"filename": "f3.wav", "label": "fake", "aasist_score": 0.97},
    ]

    summary = summarize_calibration(rows, cutoff=0.65)
    assert summary["real"]["count"] == 3
    assert summary["fake"]["count"] == 3
    assert summary["real"]["median"] == 0.4
    assert summary["fake"]["median"] == 0.94
    assert summary["separation_gap_median"] == 0.54
    assert summary["roc_auc"] == 1.0
    # At 0.65: 1 of 3 real flagged (0.72), 3 of 3 fake caught
    assert summary["fpr_at_cutoff"] == 0.3333
    assert summary["tpr_at_cutoff"] == 1.0
    # Best threshold should achieve 1.0 balanced accuracy (0% FPR, 100% TPR)
    assert summary["best_threshold"]["balanced_accuracy"] == 1.0
    assert summary["best_threshold"]["fpr"] == 0.0
    assert summary["best_threshold"]["tpr"] == 1.0
