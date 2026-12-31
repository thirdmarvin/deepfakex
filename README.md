# DeepfakeX

Standalone dual-mode forensic deepfake detection prototype combining video-face and audio analysis via FastAPI and Modal GPU workers (FTCN + AASIST ensemble).

> **Note:** DeepfakeX is developed as an independent research/challenge prototype for the January 2027 DeepfakeX Challenge and is kept isolated from `HunterShield`.

---

## Key Calibration Results (200-Clip FF++ C23 Run)

- **Video-face ROC-AUC:** `0.9500` (named FF++ generators near-ceiling at `1.0000`)
- **Locked Operating Cutoff:** `0.55`
- **Three-Band UI Readout:**
  - `< 0.35` — Likely Real
  - `0.35 – 0.55` — Review / Uncertain
  - `>= 0.55` — Likely Fake
- **Observed Domain-Shift Floor:** A `~0.3285` score cluster across 66 DFDC-style clips was verified as a domain-shift logit floor (`status=ok`, `confidence=0.85`, `faces_detected=69–96`) rather than a fallback error.
- **Calibration Artifact:** `outputs/runs/calibration_metrics_report.json`

---

## Active GPU Inference Backend

- **Active Web UI & API Gateway (Modal):** `https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run` (`web_app/modal_web.py`)
- **Active GPU Worker (Modal):** `https://thirdmarvin--deepfakex-gpu-worker-fastapi-app.us-east.modal.run` (`gpu_worker/modal_app.py`)
- **Single-Env-Var Backend Switch:** Configure `DEEPFAKEX_WORKER_URL` (see `.env.example`, with `DEEPFAKEX_GPU_BACKEND_URL` supported as a backwards-compatible alias) to swap GPU workers with zero code changes.
- **Parked Cloud Run GPU Backup:** `gpu_worker/Dockerfile.cloudrun`, `gpu_worker/cloudrun_server.py`, `docs/cloudrun_gpu_deploy.md`, and the pre-built Artifact Registry image (`us-central1-docker.pkg.dev/sixth-arc-1vg3r/deepfakex/deepfakex-gpu-worker:2a98b4c`) remain intact and ready once NVIDIA L4 quota opens on project `sixth-arc-1vg3r` (currently `0` due to `NOT_ENOUGH_USAGE_HISTORY`).

---

## Architecture & Safeguards

- **Dual-Mode Detection:** FastAPI backend orchestrating Modal GPU workers (FTCN+TT for video-face analysis and AASIST for audio analysis).
- **Silent-Video Fusion Guard:** Excludes missing audio tracks from penalizing or skewing silent video scores.
- **Check Media UI:** Synchronized playback state with clear three-band forensic readouts.
- **Isolated Phase 4 Runner (`scripts/run_phase4_eval.py`):**
  - Writes strictly under `outputs/runs/phase4/` without touching the 200-clip calibration artifacts.
  - Locks evaluation at the `0.55` operating cutoff.
  - Blocks non-relevant paths (e.g., `HunterShield`) via `is_huntershield_path`.
  - Enforces an explicit `--confirm-modal-gpu` cost gate before invoking Modal GPU inference.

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
```

---

## Phase 4 Out-of-Distribution Evaluation (SDFVD)

To verify generalization beyond the 200-clip FaceForensics++ (C23) calibration set (`ROC-AUC = 0.9500`, locked operating cutoff `0.55`), `DeepfakeX` was evaluated on a balanced **100-clip subset** of the open academic **SDFVD (Small-scale Deepfake Forgery Video Dataset)** (`nirmalgaud/small-scale-deepfake-forgery-video-dataset`, originally archived on Mendeley Data under CC BY 4.0): **50 real** clips (Pexels stock footage) and **50 fake** face-swap clips (Remaker AI / Freepik).

- **Operating Cutoff:** `0.55` (Review band: `[0.35, 0.55)`)
- **Scored Clips:** `100` (`real=50`, `fake=50`, `failed=0`)
- **Report Artifact:** `outputs/runs/phase4/phase4_eval_report.json`

| Modality | n_real | n_fake | ROC-AUC | TPR@0.55 | FPR@0.55 | F1@0.55 | BalAcc | Real Mean | Fake Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `video_face` | 50 | 50 | 0.8828 | 0.7000 | 0.1000 | 0.7778 | 0.8000 | 0.1504 | 0.6834 |
| `audio_spectrogram` | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `fused` | 50 | 50 | 0.8828 | 0.7000 | 0.1000 | 0.7778 | 0.8000 | 0.1504 | 0.6834 |

### Key Takeaways & Scope Notes
- **Strong unseen separation:** Mean scores remained clearly separated (`0.1504` real vs. `0.6834` fake), with a modest drop in ROC-AUC (`0.9500` calibration → `0.8828` out-of-distribution).
- **At the locked `0.55` cutoff:** The detector caught **35/50 (70%)** of unseen face-swap fakes while flagging **5/50 (10%)** of real clips (`Balanced Accuracy = 0.8000`, `F1 = 0.7778`).
- **Dataset limitations:** SDFVD is a **small-scale, video-only** sanity benchmark from a single face-swap generator (`Remaker AI`). Audio modality metrics (`audio_spectrogram`) are `n/a`, so `fused` scores match `video_face`.
- **Compute & isolation:** All 100 clips ran via Modal GPU (`deepfakex-gpu-worker`, stopped immediately after inference for `$0.00` idle cost). Artifacts stay isolated inside `outputs/runs/phase4/` and separate from other repositories.
