#!/usr/bin/env python3
"""Local CPU-only benchmark comparing Hugging Face audio deepfake detectors side-by-side.

Zero Modal calls; keeps gpu_worker/modal_app.py untouched.

Models benchmarked by default:
1. SpeechAntiSpoofingBenchmarks/XLSR-SLS (ONNX via onnxruntime or xlsr_sls.py PyTorch wrapper)
2. garystafford/wav2vec2-deepfake-voice-detector (Hugging Face transformers Wav2Vec2)
3. MelodyMachine/Deepfake-audio-detection-V2 (Hugging Face transformers Wav2Vec2)

Evaluates on:
- samples/calibration/{real_audio,fake_audio,clean_real,mobile_real}
- samples/calibration/stress_audio (tagged as stress_real)

Reports per-model & per-slice ROC-AUC, TPR, FPR, score stats, and per-file CPU latency.

Usage (PowerShell in C:\\deepfakex):
    pip install transformers huggingface_hub onnxruntime
    python scripts/benchmark_hf_audio_local.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calibrate_aasist_local import (  # noqa: E402
    AUDIO_EXTENSIONS,
    classify_slice,
    compute_roc_auc,
)
from deepfakex.detectors import _extract_mono_pcm  # noqa: E402

DEFAULT_MODELS: tuple[str, ...] = (
    "SpeechAntiSpoofingBenchmarks/XLSR-SLS",
    "garystafford/wav2vec2-deepfake-voice-detector",
    "MelodyMachine/Deepfake-audio-detection-V2",
)

FAKE_LABEL_TOKENS = ("fake", "spoof", "ai", "synthetic", "generated", "deepfake")
REAL_LABEL_TOKENS = ("real", "bonafide", "bona fide", "human", "authentic", "genuine")


def resolve_fake_class_index(id2label: dict[Any, str] | None) -> int:
    """Determine which output logit index corresponds to 'fake/spoof' from HF id2label."""
    if not id2label:
        return 1
    normalized = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    for idx, label in normalized.items():
        if any(tok in label for tok in FAKE_LABEL_TOKENS):
            return idx
    for idx, label in normalized.items():
        if any(tok in label for tok in REAL_LABEL_TOKENS):
            other = [k for k in normalized if k != idx]
            if other:
                return other[0]
    return 1 if 1 in normalized else 0


def _prepare_fixed_window(pcm: np.ndarray, target_len: int = 64600) -> np.ndarray:
    """Deterministic first-window crop or tile-repeat to exact target_len (matches XLSR-SLS Arena)."""
    clean = np.nan_to_num(pcm.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
    if len(clean) >= target_len:
        return clean[:target_len]
    reps = (target_len // max(1, len(clean))) + 1
    return np.tile(clean, reps)[:target_len].astype(np.float32)


class HFWav2Vec2Runner:
    """CPU-only Hugging Face transformers AutoModelForAudioClassification runner."""

    def __init__(self, model_id: str, max_seconds: float = 10.0) -> None:
        self.model_id = model_id
        self.max_samples = int(max_seconds * 16000)
        self._extractor: Any = None
        self._model: Any = None
        self._fake_idx: int = 1
        self._id2label: dict[int, str] = {}

    def load(self) -> None:
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
        self._model = AutoModelForAudioClassification.from_pretrained(self.model_id)
        self._model.to("cpu")
        self._model.eval()
        raw_map = getattr(self._model.config, "id2label", None) or {}
        self._id2label = {int(k): str(v) for k, v in raw_map.items()}
        self._fake_idx = resolve_fake_class_index(self._id2label)
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    def score_pcm(self, pcm: np.ndarray) -> tuple[float, dict[str, Any]]:
        import torch

        wav = np.nan_to_num(pcm.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        if len(wav) > self.max_samples:
            wav = wav[: self.max_samples]

        inputs = self._extractor(
            wav,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        with torch.inference_mode():
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            fake_prob = float(probs[self._fake_idx].item())
        return round(max(0.0, min(1.0, fake_prob)), 4), {
            "fake_class_index": self._fake_idx,
            "id2label": self._id2label,
        }


class XLSRSLSRunner:
    """CPU-only runner for SpeechAntiSpoofingBenchmarks/XLSR-SLS (ONNX preferred, else xlsr_sls.py)."""

    def __init__(self, model_id: str = "SpeechAntiSpoofingBenchmarks/XLSR-SLS") -> None:
        self.model_id = model_id
        self._mode: str = "unloaded"
        self._session: Any = None
        self._input_name: str = ""
        self._py_model: Any = None

    def load(self) -> None:
        from huggingface_hub import snapshot_download

        local_dir = Path(snapshot_download(repo_id=self.model_id))

        # 1. Prefer ONNX Runtime on Windows/CPU (avoids fairseq build issues)
        onnx_files = sorted(local_dir.rglob("*.onnx"))
        if onnx_files:
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                self._session = ort.InferenceSession(
                    str(onnx_files[0]),
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = self._session.get_inputs()[0].name
                self._mode = f"onnx:{onnx_files[0].name}"
                return
            except ImportError:
                pass

        # 2. Fallback to repo's xlsr_sls.py wrapper (requires fairseq / torch)
        wrapper_path = local_dir / "xlsr_sls.py"
        if not wrapper_path.is_file():
            raise RuntimeError(
                f"Neither ONNX file (with onnxruntime) nor xlsr_sls.py found in {local_dir}."
            )
        if str(local_dir) not in sys.path:
            sys.path.insert(0, str(local_dir))
        spec = importlib.util.spec_from_file_location("deepfakex_xlsr_sls", wrapper_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import {wrapper_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._py_model = mod.XLSRSLS()
        self._py_model.load()
        self._mode = "pytorch:xlsr_sls.py"

    def score_pcm(self, pcm: np.ndarray) -> tuple[float, dict[str, Any]]:
        win = _prepare_fixed_window(pcm, target_len=64600)

        if self._session is not None:
            out = self._session.run(None, {self._input_name: win[None, :]})[0]
            arr = np.asarray(out, dtype=np.float64).reshape(-1)
            if len(arr) >= 2:
                # 2-class logits/log-softmax: index 0 = spoof, index 1 = bonafide
                shifted = arr[:2] - np.max(arr[:2])
                exp = np.exp(shifted)
                fake_prob = float(exp[0] / np.sum(exp))
            else:
                # Single bonafide log-prob (<=0) or logit: convert cleanly to fake probability
                val = float(arr[0])
                fake_prob = float(1.0 - np.exp(val)) if val <= 0.0 else float(1.0 / (1.0 + np.exp(val)))
            return round(max(0.0, min(1.0, fake_prob)), 4), {"runtime": self._mode}

        if self._py_model is not None:
            score_bonafide = float(self._py_model.score(win))
            # XLSR-SLS wrapper returns log-softmax class 1 (bonafide, <= 0)
            fake_prob = (
                float(1.0 - np.exp(score_bonafide))
                if score_bonafide <= 0.0
                else float(1.0 / (1.0 + np.exp(score_bonafide)))
            )
            return round(max(0.0, min(1.0, fake_prob)), 4), {"runtime": self._mode}

        raise RuntimeError("XLSRSLSRunner.load() must be called before score_pcm().")


def build_runner(model_id: str) -> Any:
    if "xlsr-sls" in model_id.lower():
        return XLSRSLSRunner(model_id=model_id)
    return HFWav2Vec2Runner(model_id=model_id)


def summarize_model_benchmark(
    model_id: str,
    rows: list[dict[str, Any]],
    cutoff: float = 0.65,
) -> dict[str, Any]:
    """Compute per-slice ROC-AUC, TPR, FPR, score stats, and CPU latency for one model."""
    by_slice: dict[str, list[float]] = {
        "clean_real": [],
        "mobile_real": [],
        "stress_real": [],
        "fake": [],
    }
    latencies: list[float] = []

    for r in rows:
        if r.get("latency_ms") is not None:
            latencies.append(float(r["latency_ms"]))
        score = r.get("fake_score")
        sl = r.get("slice")
        if score is not None and sl in by_slice:
            by_slice[sl].append(float(score))

    all_real = by_slice["clean_real"] + by_slice["mobile_real"]
    fake = by_slice["fake"]

    def _rate_above(vals: list[float], th: float) -> float | None:
        return round(sum(1 for v in vals if v > th) / len(vals), 4) if vals else None

    def _mean_median(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mean": None, "median": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(vals)),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
        }

    lat_arr = np.asarray(latencies, dtype=np.float64) if latencies else np.asarray([], dtype=np.float64)
    return {
        "model_id": model_id,
        "cutoff": cutoff,
        "counts": {k: len(v) for k, v in by_slice.items()},
        "stats": {k: _mean_median(v) for k, v in by_slice.items()},
        "roc_auc": {
            "overall_real_vs_fake": compute_roc_auc(all_real, fake),
            "clean_real_vs_fake": compute_roc_auc(by_slice["clean_real"], fake),
            "mobile_real_vs_fake": compute_roc_auc(by_slice["mobile_real"], fake),
            "stress_real_vs_fake": compute_roc_auc(by_slice["stress_real"], fake),
        },
        "tpr_fake_at_cutoff": _rate_above(fake, cutoff),
        "fpr_at_cutoff": {
            "clean_real": _rate_above(by_slice["clean_real"], cutoff),
            "mobile_real": _rate_above(by_slice["mobile_real"], cutoff),
            "stress_real": _rate_above(by_slice["stress_real"], cutoff),
            "overall_real": _rate_above(all_real, cutoff),
        },
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 1) if len(lat_arr) else None,
            "p50": round(float(np.median(lat_arr)), 1) if len(lat_arr) else None,
            "p95": round(float(np.percentile(lat_arr, 95)), 1) if len(lat_arr) else None,
        },
    }


def collect_benchmark_files(
    calibration_dir: Path,
    stress_dir: Path | None = None,
) -> list[tuple[Path, str]]:
    """Collect (file_path, slice_name) tuples across clean_real, mobile_real, fake, and stress_real."""

    def _list(folder: Path) -> list[Path]:
        if not folder.is_dir():
            return []
        return sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )

    items: list[tuple[Path, str]] = []
    for f in _list(calibration_dir / "clean_real"):
        items.append((f, "clean_real"))
    for f in _list(calibration_dir / "mobile_real"):
        items.append((f, "mobile_real"))
    for f in _list(calibration_dir / "real_audio"):
        items.append((f, classify_slice(f, "real")))
    for f in _list(calibration_dir / "fake_audio"):
        items.append((f, "fake"))

    effective_stress = stress_dir if stress_dir is not None else (calibration_dir / "stress_audio")
    for f in _list(effective_stress):
        items.append((f, "stress_real"))
    return items


def _print_comparison_table(summaries: list[dict[str, Any]]) -> None:
    print("\n### Side-by-Side Hugging Face Audio Detector Comparison (Local CPU)")
    print(
        "| model | AUC(all) | AUC(clean) | AUC(mobile) | AUC(stress) | "
        "TPR(fake) | FPR(clean) | FPR(mobile) | FPR(stress) | lat_mean_ms | lat_p95_ms |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in summaries:
        if s.get("error"):
            print(f"| {s['model_id']} | ERR | — | — | — | — | — | — | — | — | — |")
            continue
        auc = s["roc_auc"]
        fpr = s["fpr_at_cutoff"]
        lat = s["latency_ms"]
        print(
            f"| {s['model_id']} | {auc['overall_real_vs_fake']} | "
            f"{auc['clean_real_vs_fake']} | {auc['mobile_real_vs_fake']} | "
            f"{auc['stress_real_vs_fake']} | {s['tpr_fake_at_cutoff']} | "
            f"{fpr['clean_real']} | {fpr['mobile_real']} | {fpr['stress_real']} | "
            f"{lat['mean']} | {lat['p95']} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local CPU-only benchmark for Hugging Face audio deepfake detectors."
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=REPO_ROOT / "samples" / "calibration",
    )
    parser.add_argument(
        "--stress-dir",
        type=Path,
        default=None,
        help="Optional stress_audio dir (default: <calibration-dir>/stress_audio)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Hugging Face model IDs to benchmark",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=0.65,
        help="Fake threshold cutoff for TPR/FPR reporting (default: 0.65)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs" / "hf_audio_benchmark_report.json",
    )
    args = parser.parse_args(argv)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg was not found on PATH. Install FFmpeg first.")

    files = collect_benchmark_files(args.calibration_dir, args.stress_dir)
    if not files:
        raise FileNotFoundError(f"No audio files found under {args.calibration_dir}.")

    print(f"Pre-decoding {len(files)} audio file(s) to 16 kHz mono PCM via ffmpeg...")
    decoded: list[tuple[Path, str, np.ndarray | None]] = [
        (path, sl, _extract_mono_pcm(path, ffmpeg_bin, sample_rate=16000))
        for path, sl in files
    ]

    summaries: list[dict[str, Any]] = []
    per_model_rows: dict[str, list[dict[str, Any]]] = {}

    for model_id in args.models:
        print(f"\n=== Benchmarking {model_id} (CPU-only) ===")
        runner = build_runner(model_id)
        t_load = time.perf_counter()
        try:
            runner.load()
        except Exception as exc:  # noqa: BLE001
            print(f"  [SKIPPED] Could not load {model_id}: {exc}")
            summaries.append({"model_id": model_id, "error": str(exc)})
            continue
        load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
        print(f"  Loaded in {load_ms:.1f} ms")

        rows: list[dict[str, Any]] = []
        for path, sl, pcm in decoded:
            if pcm is None or len(pcm) < 1600:
                rows.append(
                    {
                        "filename": path.name,
                        "slice": sl,
                        "fake_score": None,
                        "latency_ms": None,
                        "error": "Insufficient PCM samples",
                    }
                )
                continue

            t0 = time.perf_counter()
            try:
                fake_score, extra = runner.score_pcm(pcm)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                rows.append(
                    {
                        "filename": path.name,
                        "slice": sl,
                        "fake_score": fake_score,
                        "latency_ms": lat_ms,
                        **extra,
                    }
                )
                print(f"  [{sl:11s}] {path.name:<45s} score={fake_score:.4f} ({lat_ms:.0f} ms)")
            except Exception as exc:  # noqa: BLE001
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                rows.append(
                    {
                        "filename": path.name,
                        "slice": sl,
                        "fake_score": None,
                        "latency_ms": lat_ms,
                        "error": str(exc),
                    }
                )

        summary = summarize_model_benchmark(model_id, rows, cutoff=args.cutoff)
        summary["load_ms"] = load_ms
        summaries.append(summary)
        per_model_rows[model_id] = rows

    _print_comparison_table(summaries)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_dir": str(args.calibration_dir),
        "cutoff": args.cutoff,
        "file_count": len(files),
        "summaries": summaries,
        "per_model_files": per_model_rows,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
