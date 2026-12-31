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

## Prerequisites (Standard Billed GCP Project)

Ensure Cloud Run, Cloud Build, and Artifact Registry APIs are enabled and an Artifact Registry Docker repository exists in your chosen L4-capable region (e.g., `us-central1` or `europe-west4`):

```bash
gcloud artifacts repositories create deepfakex \
  --project="${PROJECT_ID}" \
  --repository-format=docker \
  --location="${REGION}" \
  --quiet
```

## Build & Deploy

### Bash / Linux / macOS
```bash
PROJECT_ID="your-gcp-project" REGION="us-central1" ./scripts/deploy_cloudrun_gpu.sh
```

### Windows PowerShell (`C:\deepfakex`)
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

## Verify `/healthz` and Run Modal vs. Cloud Run Parity Check

```powershell
$CLOUDRUN_URL = (gcloud run services describe deepfakex-gpu-worker --project=$PROJECT_ID --region=$REGION --format="value(status.url)" --quiet).Trim()
$ID_TOKEN = (gcloud auth print-identity-token --quiet).Trim()

# 1. Readiness check (HTTP 200 only after all weights are loaded)
curl.exe -fsS -H "Authorization: Bearer $ID_TOKEN" "$CLOUDRUN_URL/healthz"

# 2. Modal vs. Cloud Run GPU parity check on fake.mp4
python scripts/parity_check.py `
  --clip fake.mp4 `
  --modal-url "https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run" `
  --cloudrun-url "$CLOUDRUN_URL" `
  --cloudrun-token "$ID_TOKEN" `
  --out-json outputs/runs/parity_modal_vs_cloudrun_fake.json
```
