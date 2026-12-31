#!/usr/bin/env bash
# Deploy DeepfakeX GPU inference worker to Google Cloud Run + NVIDIA L4 GPU.
#
# Usage:
#   PROJECT_ID="your-gcp-project" REGION="us-central1" ./scripts/deploy_cloudrun_gpu.sh
#
# Optional overrides:
#   SERVICE_NAME="deepfakex-gpu-worker"
#   AR_REPO="deepfakex"
#   BAKE_WEIGHTS="1"   # 1 = bake weights into image (fastest cold start); 0 = mount GCS at /weights

set -euo pipefail

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-deepfakex-gpu-worker}"
AR_REPO="${AR_REPO:-deepfakex}"
BAKE_WEIGHTS="${BAKE_WEIGHTS:-1}"
GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${SERVICE_NAME}:${GIT_COMMIT}"

echo "=== DeepfakeX Cloud Run GPU (NVIDIA L4) Build & Deploy ==="
echo "Project      : ${PROJECT_ID}"
echo "Region       : ${REGION}"
echo "Service      : ${SERVICE_NAME}"
echo "Image        : ${IMAGE_URI}"
echo "Bake weights : ${BAKE_WEIGHTS}"
echo ""

# 1. Build container image via Cloud Build using gpu_worker/Dockerfile.cloudrun
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud builds submit \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --config=/dev/stdin \
  --quiet \
  . <<EOF
steps:
  - name: "gcr.io/cloud-builders/docker"
    args:
      - "build"
      - "-f"
      - "gpu_worker/Dockerfile.cloudrun"
      - "--build-arg"
      - "BAKE_WEIGHTS=${BAKE_WEIGHTS}"
      - "--build-arg"
      - "GIT_COMMIT=${GIT_COMMIT}"
      - "-t"
      - "${IMAGE_URI}"
      - "."
images:
  - "${IMAGE_URI}"
timeout: "1800s"
options:
  machineType: "E2_HIGHCPU_8"
EOF

# 2. Deploy to Cloud Run with full NVIDIA L4 GPU (fractional GPU unsupported on L4),
#    non-zonal redundancy (lower cost), instance-based billing (--no-cpu-throttling),
#    scale-to-zero (--min-instances=0), concurrency=1, and private IAM auth.
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE_URI}" \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --cpu=4 \
  --memory=16Gi \
  --no-gpu-zonal-redundancy \
  --no-cpu-throttling \
  --min-instances=0 \
  --concurrency=1 \
  --no-allow-unauthenticated \
  --port=8080 \
  --timeout=300 \
  --set-env-vars="DEEPFAKEX_GIT_COMMIT=${GIT_COMMIT},DEEPFAKEX_ENABLE_MATH_TELEMETRY=1" \
  --quiet

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format="value(status.url)" \
  --quiet)"

echo ""
echo "Deployed Cloud Run GPU service: ${SERVICE_URL}"
echo "Verify /healthz (authenticated):"
echo "  curl -fsS -H \"Authorization: Bearer \$(gcloud auth print-identity-token)\" \"${SERVICE_URL}/healthz\""
