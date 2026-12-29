# DeepfakeX Challenge — Standalone Dual-Mode Forensics & Provenance

Standalone repository for the **DeepfakeX Challenge** (deadline: **2027-01-30**), covering both tracks:
- **Deepfake Detection & Analysis**
- **Content Authenticity & Verification**

> **Standalone rule:** No HunterShield UI/code edits during the challenge build. Any future HunterShield integration will be an opt-in API bridge behind Fake-Face/Voice Guard only after submission.

## Repository Layout (Phase 1)

```text
deepfakex/
├── plan.json                        # 4-phase challenge roadmap
├── samples/
│   ├── real/                        # Unmodified real reference clips
│   ├── fake/                        # Unmodified synthetic/deepfake clips
│   └── compressed/                  # WhatsApp/social re-compressed copies (CRF 32, 720p max)
├── outputs/                         # Saved JSON evidence dossiers
├── scripts/
│   └── recompress_stress_set.py     # Batch CRF 32 / 720p stress-set generator
├── src/
│   └── deepfakex/
│       ├── app.py                   # FastAPI service (/health, /analyze)
│       ├── forensics.py             # SHA-256 + ffprobe metadata extraction
│       └── schemas.py               # Evidence dossier Pydantic models
└── tests/
    ├── test_api.py
    └── test_recompress.py
```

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

### 3. Run the FastAPI `/analyze` Skeleton

```bash
PYTHONPATH=src uvicorn deepfakex.app:app --reload --port 8000
```

Test with `curl`:
```bash
curl http://127.0.0.1:8000/health
curl -X POST "http://127.0.0.1:8000/analyze" -F "file=@samples/real/example.mp4"
```

Every `/analyze` call computes the file's SHA-256 digest, extracts `ffprobe` container/stream metadata, returns a structured Phase 1 dossier, and saves it to `outputs/`.

### 4. Generate the WhatsApp / Social Stress Set (CRF 32, 720p Max)

Drop your real clips into `samples/real/` and synthetic clips into `samples/fake/`, then run:
```bash
python scripts/recompress_stress_set.py
```

This creates H.264 CRF 32, max-720p, 96 kbps AAC, metadata-stripped copies in `samples/compressed/` along with `samples/compressed/manifest.json`.

### 5. Run Tests

```bash
pytest
```
