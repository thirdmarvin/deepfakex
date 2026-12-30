# DeepfakeX

Standalone dual-mode forensic deepfake detection prototype combining video-face and audio analysis via FastAPI and Modal GPU workers (FTCN + AASIST ensemble).

> **Note:** DeepfakeX is developed as an independent research/challenge prototype for the January 2027 DeepfakeX Challenge and is kept isolated from `HunterShield`.

---

## Key Calibration Results (200-Clip FF++ C23 Run)

* **Video-face ROC-AUC:** `0.9500` (named FF++ generators near-ceiling at `1.0000`)
* **Locked Operating Cutoff:** `0.55`
* **Three-Band UI Readout:**
  * `< 0.35` — Likely Real
  * `0.35 – 0.55` — Review / Uncertain
  * `>= 0.55` — Likely Fake
* **Observed Domain-Shift Floor:** A `~0.3285` score cluster across 66 DFDC-style clips was verified as a domain-shift logit floor (`status=ok`, `confidence=0.85`, `faces_detected=69–96`) rather than a fallback error.
* **Calibration Artifact:** `outputs/runs/calibration_metrics_report.json`

---

## Architecture & Safeguards

* **Dual-Mode Detection:** FastAPI backend orchestrating Modal GPU workers (FTCN+TT for video-face analysis and AASIST for audio analysis).
* **Silent-Video Fusion Guard:** Excludes missing audio tracks from penalizing or skewing silent video scores.
* **Check Media UI:** Synchronized playback state with clear three-band forensic readouts.
* **Isolated Phase 4 Runner (`scripts/run_phase4_eval.py`):**
  * Writes strictly under `outputs/runs/phase4/` without touching the 200-clip calibration artifacts.
  * Locks evaluation at the `0.55` operating cutoff.
  * Blocks non-relevant paths (e.g., `HunterShield`) via `is_huntershield_path`.
  * Enforces an explicit `--confirm-modal-gpu` cost gate before invoking Modal GPU inference.

---

## Running Phase 4 Out-of-Distribution Evaluation

```powershell
# 1. Validate dataset & preview dry-run ($0.00 local)
python scripts/run_phase4_eval.py validate --dataset-dir "samples\phase4\deepfake_eval_2024"
python scripts/run_phase4_eval.py infer --dry-run

# 2. Live Modal GPU inference (only when explicitly confirmed)
modal deploy gpu_worker/modal_app.py
python scripts/run_phase4_eval.py infer --confirm-modal-gpu
modal app stop deepfakex-gpu-worker

# 3. Evaluate at locked 0.55 cutoff ($0.00 local)
python scripts/run_phase4_eval.py evaluate
