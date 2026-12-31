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

## Post-Quota Deploy (No Rebuild)

The GPU container image is already built and pushed to Artifact Registry:
`us-central1-docker.pkg.dev/sixth-arc-1vg3r/deepfakex/deepfakex-gpu-worker:2a98b4c`

Once your NVIDIA L4 quota request is approved in Google Cloud Console, **you do not need to rebuild the Docker image**.

### 1. Check `run.googleapis.com` GPU Quota IDs & Current Limits
```bash
gcloud quotas info list \
  --service=run.googleapis.com \
  --project="sixth-arc-1vg3r" \
  --filter="quotaId~gpu OR metric~gpu" \
  --limit=50 \
  --format="table(quotaId,metricDisplayName,dimensionsInfos)" \
  --quiet
```

### 2. Deploy the Already-Built Image Directly (Cloud Shell)
Override `IMAGE_URI` if you ever want to deploy a different pre-built Artifact Registry tag without rebuilding:

```bash
export PROJECT_ID="sixth-arc-1vg3r"
export REGION="us-central1"
export SERVICE_NAME="deepfakex-gpu-worker"
export IMAGE_URI="${IMAGE_URI:-us-central1-docker.pkg.dev/sixth-arc-1vg3r/deepfakex/deepfakex-gpu-worker:2a98b4c}"

CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE_URI}" \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --no-gpu-zonal-redundancy \
  --cpu=4 \
  --memory=16Gi \
  --no-cpu-throttling \
  --concurrency=1 \
  --min-instances=0 \
  --max-instances=1 \
  --no-allow-unauthenticated \
  --port=8080 \
  --timeout=300 \
  --set-env-vars="DEEPFAKEX_GIT_COMMIT=2a98b4c,DEEPFAKEX_ENABLE_MATH_TELEMETRY=1" \
  --quiet

export CLOUDRUN_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format="value(status.url)" \
  --quiet)"

curl -fsS -H "Authorization: Bearer $(gcloud auth print-identity-token --quiet)" "${CLOUDRUN_URL}/healthz"
echo ""
echo "CLOUDRUN_URL=${CLOUDRUN_URL}"
```

> **Optional `IMAGE_URI` override:** Set `export IMAGE_URI="us-central1-docker.pkg.dev/sixth-arc-1vg3r/deepfakex/deepfakex-gpu-worker:<TAG>"` before running the command above to deploy any pre-built image tag directly without triggering Cloud Build or rebuilding `Dockerfile.cloudrun`.

---

## Option A: Deploy via Google Cloud Shell (No Local `gcloud` Needed on Windows)

If your Windows PC does not have `gcloud` installed, open [Google Cloud Shell](https://console.cloud.google.com/?cloudshell=true&utm_source=antigravity) and run:

```bash
# 1. Clone (or update) the repo inside Cloud Shell
if [ -d ~/deepfakex ]; then
  cd ~/deepfakex && git pull origin main
else
  git clone https://github.com/thirdmarvin/deepfakex.git ~/deepfakex && cd ~/deepfakex
fi

# 2. Set your billed GCP project & L4-capable region (us-central1 or europe-west4)
export PROJECT_ID="sixth-arc-1vg3r"
export REGION="us-central1"

# 3. Enable required APIs if missing, create Artifact Registry repo, build image, and deploy to Cloud Run L4
PROJECT_ID="${PROJECT_ID}" REGION="${REGION}" ENABLE_APIS=1 ./scripts/deploy_cloudrun_gpu.sh

# 4. Verify /healthz (HTTP 200 only after all 4 weights load) & print the real https://...run.app URL
export CLOUDRUN_URL="$(gcloud run services describe deepfakex-gpu-worker \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format="value(status.url)" \
  --quiet)"

curl -fsS -H "Authorization: Bearer $(gcloud auth print-identity-token --quiet)" "${CLOUDRUN_URL}/healthz"
echo ""
echo "CLOUDRUN_URL=${CLOUDRUN_URL}"
```

When you are ready to run the Windows parity check, mint a fresh token right before running (never paste `ID_TOKEN` into chat):

```bash
gcloud auth print-identity-token --quiet
```

> **Note:** Identity tokens expire after ~1 hour.

---

## Troubleshooting: Empty `CLOUDRUN_URL`

If `CLOUDRUN_URL=` prints empty after running commands in Cloud Shell:

1. **Check whether `deepfakex-gpu-worker` exists in any region:**
   ```bash
   gcloud run services list --project=sixth-arc-1vg3r --limit=20 --quiet
   ```
   If it appears in another region (e.g., `europe-west4`), update `export REGION="<that-region>"`.
2. **Check whether the build or deploy step failed:**
   - Ensure billing is active on `sixth-arc-1vg3r` and APIs (`run.googleapis.com`, `cloudbuild.googleapis.com`, `artifactregistry.googleapis.com`) are enabled (`ENABLE_APIS=1` handles API enablement automatically).
   - Inspect recent Cloud Build logs:
     ```bash
     gcloud builds list --project=sixth-arc-1vg3r --region=us-central1 --limit=5 --quiet
     ```
3. **Check `nvidia-l4` GPU quota / regional availability:**
   - Cloud Run L4 GPUs require billing + L4 GPU quota in the target region (`us-central1`, `europe-west4`, `us-east4`, or `asia-southeast1`).
   - If `us-central1` reports GPU quota/capacity error, retry with `REGION="europe-west4"`:
     ```bash
     PROJECT_ID="sixth-arc-1vg3r" REGION="europe-west4" ENABLE_APIS=1 ./scripts/deploy_cloudrun_gpu.sh
     ```

---

## Option B: Deploy from a Machine with `gcloud` Installed

### Bash / Linux / macOS
```bash
PROJECT_ID="sixth-arc-1vg3r" REGION="us-central1" ENABLE_APIS=1 ./scripts/deploy_cloudrun_gpu.sh
```

### Windows PowerShell (`C:\deepfakex`, if `gcloud` is installed)
```powershell
$PROJECT_ID = "sixth-arc-1vg3r"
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

Once you have the real `https://...run.app` `CLOUDRUN_URL` and a freshly minted `ID_TOKEN` from Cloud Shell, run locally from `C:\deepfakex` (no local `gcloud` required):

```powershell
cd C:\deepfakex
.\.venv\Scripts\Activate.ps1
git pull origin main

$CLOUDRUN_URL = "<PASTE_CLOUDRUN_URL>"
$ID_TOKEN = "<PASTE_FRESH_ID_TOKEN>"

python scripts/parity_check.py `
  --clip "samples/calibration/Heygen fake sample/fake.mp4" `
  --modal-url "https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run" `
  --cloudrun-url "$CLOUDRUN_URL" `
  --cloudrun-token "$ID_TOKEN" `
  --out-json outputs/runs/parity_modal_vs_cloudrun_fake.json
```
