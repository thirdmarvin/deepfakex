#!/usr/bin/env bash
# Deploy DeepfakeX GPU inference worker to Google Cloud Run + NVIDIA L4 GPU.
#
# Usage (Google Cloud Shell or any shell with gcloud):
#   PROJECT_ID="sixth-arc-1vg3r" REGION="us-central1" ENABLE_APIS=1 ./scripts/deploy_cloudrun_gpu.sh
#
# Optional overrides:
#   SERVICE_NAME="deepfakex-gpu-worker"
#   AR_REPO="deepfakex"
#   BAKE_WEIGHTS="1"   # 1 = bake weights into image (fastest cold start); 0 = mount GCS at /weights
#   ENABLE_APIS="0"    # Set to 1 to auto-enable run/cloudbuild/artifactregistry APIs if missing

set -euo pipefail

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-deepfakex-gpu-worker}"
AR_REPO="${AR_REPO:-deepfakex}"
BAKE_WEIGHTS="${BAKE_WEIGHTS:-1}"
ENABLE_APIS="${ENABLE_APIS:-0}"
GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${SERVICE_NAME}:${GIT_COMMIT}"

echo "=== DeepfakeX Cloud Run GPU (NVIDIA L4) Build & Deploy ==="
echo "Project      : ${PROJECT_ID}"
echo "Region       : ${REGION}"
echo "Service      : ${SERVICE_NAME}"
echo "Image        : ${IMAGE_URI}"
echo "Bake weights : ${BAKE_WEIGHTS}"
echo ""

# 0. Check required GCP APIs (enable if ENABLE_APIS=1)
REQUIRED_APIS=(
  "run.googleapis.com"
  "cloudbuild.googleapis.com"
  "artifactregistry.googleapis.com"
)
ENABLED_APIS="$(gcloud services list --enabled --project="${PROJECT_ID}" --limit=500 --format="value(config.name)" --quiet 2>/dev/null || true)"
MISSING_APIS=()
for api in "${REQUIRED_APIS[@]}"; do
  if ! printf '%s\n' "${ENABLED_APIS}" | grep -qx "${api}"; then
    MISSING_APIS+=("${api}")
  fi
done

if [ "${#MISSING_APIS[@]}" -gt 0 ]; then
  if [ "${ENABLE_APIS}" = "1" ]; then
    echo "Enabling missing APIs: ${MISSING_APIS[*]}"
    CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud services enable "${MISSING_APIS[@]}" \
      --project="${PROJECT_ID}" \
      --quiet
  else
    echo "ERROR: Missing required GCP APIs on ${PROJECT_ID}: ${MISSING_APIS[*]}" >&2
    echo "Re-run with ENABLE_APIS=1 or enable them manually:" >&2
    echo "  gcloud services enable ${MISSING_APIS[*]} --project=${PROJECT_ID} --quiet" >&2
    exit 1
  fi
fi

# 1. Check whether the service already exists in any region
echo "Checking existing Cloud Run services named '${SERVICE_NAME}' in ${PROJECT_ID}..."
gcloud run services list \
  --project="${PROJECT_ID}" \
  --filter="metadata.name=${SERVICE_NAME}" \
  --limit=20 \
  --format="table(metadata.name,region,status.url)" \
  --quiet || true

# 2. Ensure Artifact Registry Docker repository exists in REGION
if ! gcloud artifacts repositories describe "${AR_REPO}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --quiet >/dev/null 2>&1; then
  echo "Creating Artifact Registry repository '${AR_REPO}' in ${REGION}..."
  gcloud artifacts repositories create "${AR_REPO}" \
    --project="${PROJECT_ID}" \
    --repository-format=docker \
    --location="${REGION}" \
    --quiet
fi

# 3. Build container image via Cloud Build using a real temporary .yaml config file
TMP_CB="$(mktemp /tmp/deepfakex_cloudbuild_XXXXXX.yaml)"
trap 'rm -f "${TMP_CB}"' EXIT

cat >"${TMP_CB}" <<EOF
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

echo "Submitting Cloud Build using ${TMP_CB}..."
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud builds submit \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --config="${TMP_CB}" \
  --quiet \
  .

# 4. Deploy to Cloud Run with full NVIDIA L4 GPU (fractional GPU unsupported on L4),
#    non-zonal redundancy (lower cost), instance-based billing (--no-cpu-throttling),
#    scale-to-zero (--min-instances=0), concurrency=1, and private IAM auth.
echo "Deploying ${SERVICE_NAME} to Cloud Run (${REGION}, 1x nvidia-l4)..."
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

if [ -z "${SERVICE_URL}" ]; then
  echo "ERROR: Service URL is empty after deploy. Check Cloud Run services list:" >&2
  echo "  gcloud run services list --project=${PROJECT_ID} --limit=20 --quiet" >&2
  exit 1
fi

echo ""
echo "Deployed Cloud Run GPU service: ${SERVICE_URL}"
echo "Verify /healthz (authenticated):"
echo "  curl -fsS -H \"Authorization: Bearer \$(gcloud auth print-identity-token --quiet)\" \"${SERVICE_URL}/healthz\""
