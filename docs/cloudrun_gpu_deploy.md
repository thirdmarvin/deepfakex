# Deploying DeepfakeX GPU Worker on Google Cloud Run + NVIDIA L4

This guide deploys [`gpu_worker/cloudrun_server.py`](../gpu_worker/cloudrun_server.py) via [`gpu_worker/Dockerfile.cloudrun`](../gpu_worker/Dockerfile.cloudrun) on **Google Cloud Run with a full NVIDIA L4 GPU**, keeping the locked `0.55` operating cutoff, `MODALITY_CONFLICT` rules, and `deepfakex_forensic_report.v1` contract identical to Modal.

## Architecture & Cost Guardrails

| Flag | Setting | Rationale |
| :--- | :--- | :--- |
| `--gpu=1` | Full NVIDIA L4 | Fractional GPU is not supported on L4. |
| `--gpu-type=nvidia-l4` | NVIDIA L4 (24 GB VRAM) | Matches Modal L4 inference precision & VRAM headroom. |
| `--cpu=4` / `--memory=16Gi` | Minimum required for 1× L4 | Required floor by Cloud Run GPU. |
| `--no-gpu-zonal-redundancy` | Non-zonal L4 pricing | Lowers GPU hourly rate for non-HA inference workloads. |
| `--no-cpu-throttling` | Instance-based billing | Keeps CPU allocated for FFmpeg/YuNet/FFT during startup & inference. |
| `--min-instances=0` | Scale to zero | **$0.00 idle billing** when no requests are active. |
| `--concurrency=1` | 1 request per GPU instance | Prevents VRAM OOM contention across concurrent video decodes. |
| `--no-allow-unauthenticated` | IAM-protected endpoint | Requires Google Identity Token (`Authorization: Bearer ...`). |

## Startup Readiness (`/healthz`)

`gpu_worker/cloudrun_server.py` eagerly loads all four weight sets **once** during FastAPI startup lifespan:
1. **YuNet** (`face_detection_yunet_2023mar.onnx`)
2. **FTCN+TT** (`ftcn_tt.pth`)
3. **Wav2Vec2** (`garystafford/wav2vec2-deepfake-voice-detector`)
4. **XLSR-SLS ONNX** (`SpeechAntiSpoofingBenchmarks/XLSR-SLS`)

`GET /healthz` returns **HTTP 503** while weights are loading (or if any weight fails) and returns **HTTP 200** only once all four are loaded in memory.

---

## Option A: Deploy via Google Cloud Shell (No Local `gcloud` Needed on Windows)

If your Windows PC does not have `gcloud` installed, open [Google Cloud Shell](https://console.cloud.google.com/?cloudshell=true&utm_source=antigravity) in your browser and run:

```bash
# 1. Clone (or update) the repo inside Cloud Shell
if [ -d ~/deepfakex ]; then
  cd ~/deepfakex && git pull origin main
else
  git clone https://github.com/thirdmarvin/deepfakex.git ~/deepfakex && cd ~/deepfakex
fi

# 2. Set your billed GCP project & L4-capable region (us-central1 or europe-west4)
export PROJECT_ID="$(gcloud config get-value project --quiet)"
export REGION="us-central1"
echo "Using PROJECT_ID=${PROJECT_ID}, REGION=${REGION}"

# 3. Create Artifact Registry Docker repo (skip if it already exists)
gcloud artifacts repositories describe deepfakex \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --quiet >/dev/null 2>&1 || \
gcloud artifacts repositories create deepfakex \
  --project="${PROJECT_ID}" \
  --repository-format=docker \
  --location="${REGION}" \
  --quiet

# 4. Build image via Cloud Build & deploy to Cloud Run + NVIDIA L4
PROJECT_ID="${PROJECT_ID}" REGION="${REGION}" ./scripts/deploy_cloudrun_gpu.sh

# 5. Verify /healthz (HTTP 200 only after all 4 weights load) & print URL + token
export CLOUDRUN_URL="$(gcloud run services describe deepfakex-gpu-worker \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format="value(status.url)" \
  --quiet)"
export ID_TOKEN="$(gcloud auth print-identity-token --quiet)"

curl -fsS -H "Authorization: Bearer ${ID_TOKEN}" "${CLOUDRUN_URL}/healthz"
echo ""
echo "CLOUDRUN_URL=${CLOUDRUN_URL}"
echo "ID_TOKEN=${ID_TOKEN}"
```

> **Note:** Identity tokens expire after ~1 hour. Re-run `gcloud auth print-identity-token --quiet` in Cloud Shell if you need a fresh token later.

---

## Option B: Deploy from a Machine with `gcloud` Installed

### Prerequisites (Standard Billed GCP Project)
Ensure Cloud Run, Cloud Build, and Artifact Registry APIs are enabled and create the `deepfakex` Docker repository:

```bash
gcloud artifacts repositories create deepfakex \
  --project="${PROJECT_ID}" \
  --repository-format=docker \
  --location="${REGION}" \
  --quiet
```

### Bash / Linux / macOS
```bash
PROJECT_ID="your-gcp-project" REGION="us-central1" ./scripts/deploy_cloudrun_gpu.sh
```

### Windows PowerShell (`C:\deepfakex`, if `gcloud` is installed)
```powershell
$PROJECT_ID = "your-gcp-project"
$REGION = "us-central1"
$SERVICE = "deepfakex-gpu-worker"
$GIT_COMMIT = (git rev-parse --short HEAD).Trim()
$IMAGE = "$REGION-docker.pkg.dev/$PROJECT_ID/deepfakex/${SERVICE}:$GIT_COMMIT"

$env:CLOUDSDK_CORE_INTERACTIVE_UX_STYLE = "OFF"
gcloud run deploy $SERVICE `
  --project=$PROJECT_ID `
  --region=$REGION `
  --image=$IMAGE `
  --gpu=1 `
  --gpu-type=nvidia-l4 `
  --cpu=4 `
  --memory=16Gi `
  --no-gpu-zonal-redundancy `
  --no-cpu-throttling `
  --min-instances=0 `
  --concurrency=1 `
  --no-allow-unauthenticated `
  --port=8080 `
  --timeout=300 `
  --set-env-vars="DEEPFAKEX_GIT_COMMIT=$GIT_COMMIT,DEEPFAKEX_ENABLE_MATH_TELEMETRY=1" `
  --quiet
```

---

## Run Modal vs. Cloud Run GPU Parity Check from Windows PowerShell

Once you have `CLOUDRUN_URL` and `ID_TOKEN` from Cloud Shell, run the parity check locally from `C:\deepfakex` (no local `gcloud` required):

```powershell
cd C:\deepfakex
.\.venv\Scripts\Activate.ps1
git pull origin main

$CLOUDRUN_URL = "<PASTE_CLOUDRUN_URL>"
$ID_TOKEN = "<PASTE_ID_TOKEN>"

python scripts/parity_check.py `
  --clip "samples/calibration/Heygen fake sample/fake.mp4" `
  --modal-url "https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run" `
  --cloudrun-url "$CLOUDRUN_URL" `
  --cloudrun-token "$ID_TOKEN" `
  --out-json outputs/runs/parity_modal_vs_cloudrun_fake.json
```
