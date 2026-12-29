# DeepfakeX Challenge — Standalone Dual-Mode Forensics & Provenance

Standalone repository for the **DeepfakeX Challenge** (deadline: **2027-01-30**), covering both tracks:
- **Deepfake Detection & Analysis**
- **Content Authenticity & Verification**

> **Standalone rule:** No HunterShield UI/code edits during the challenge build. Any future HunterShield integration will be an opt-in API bridge behind Fake-Face/Voice Guard only after submission.

## Current Status (Phases 1 & 2 Implemented)
- **Phase 1 (Complete):** Repository layout (`samples/{real,fake,compressed}`, `outputs/`, `src/`), FastAPI `/analyze` with SHA-256 + `ffprobe` metadata, and WhatsApp/social CRF 32 / 720p stress-set re-compression script.
- **Phase 2 (Foundation Complete):**
  - C2PA Content Credentials verification (`c2pa-python`) + container/transcoder/AI-tag metadata forensics ([`src/deepfakex/provenance.py`](src/deepfakex/provenance.py)).
  - Compression quality analyzer + CPU baseline video/face, audio spectrogram, and lip-sync telemetry extractors with a pluggable remote GPU backend hook (`DEEPFAKEX_GPU_BACKEND_URL` for Modal, RunPod, Cloud Run GPU, or future DESC SARAAB weights) ([`src/deepfakex/detectors.py`](src/deepfakex/detectors.py)).
  - Calibrated verdict fusion with an **explicit `inconclusive` band** (`[0.35, 0.65]` standard, widened to `[0.25, 0.75]` under heavy compression) ([`src/deepfakex/calibration.py`](src/deepfakex/calibration.py)).
- **Research Notes:** See [`docs/research_notes.md`](docs/research_notes.md) for verified DESC SARAAB release status and DeepfakeX portal notes.

## Quick Start

### 1. Prerequisites
- Python 3.10+
- `ffmpeg` and `ffprobe` on `PATH`

### 2. Install Dependencies

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (`C:\deepfakex`):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(For Modal / RunPod / Cloud Run GPU workers, install `requirements-gpu.txt`.)*

### 3. Run the FastAPI `/analyze` Service

```bash
PYTHONPATH=src uvicorn deepfakex.app:app --reload --port 8000
```

Optional environment variables:
- `DEEPFAKEX_OUTPUTS_DIR`: override where JSON dossiers are saved (default: `./outputs`)
- `DEEPFAKEX_GPU_BACKEND_URL`: optional GPU inference worker base URL (`POST /infer`)
- `DEEPFAKEX_GPU_BACKEND_TOKEN`: optional Bearer token for the GPU worker
- `DEEPFAKEX_GPU_TIMEOUT_SEC`: remote GPU read timeout in seconds (default: `240`, connect timeout `30s`)
- `DEEPFAKEX_REQUIRE_GPU`: set to `1` during benchmarking to return HTTP `503` instead of falling back to `cpu_forensic_baseline`

### 4. Forensic Safeguards & Output Organization
- **No-face safeguard:** Frame extraction preserves portrait/landscape aspect ratios (`640x640` letterbox/pillarbox) before OpenCV Haar face cropping. If a clip genuinely has no detectable face across sampled frames, `video_face` explicitly emits `status="not_applicable"`, `fake_probability=null`, `confidence=0.0` (and `lip_sync` also remains `not_applicable`) rather than fabricating a facial score—allowing audio anti-spoofing (`AASIST`) and provenance signals to drive calibration cleanly.
- **Archiving runs (`outputs/runs/`):** Keep active submission dossiers in `outputs/` and archive earlier baseline or ablation dossiers (e.g., audio-only runs) under `outputs/runs/`.

### 5. Generate the WhatsApp / Social Stress Set (CRF 32, 720p Max)

Drop your real clips into `samples/real/` and synthetic clips into `samples/fake/`, then run:
```bash
python scripts/recompress_stress_set.py
```

### 6. Run Tests

```bash
pytest -v
```

