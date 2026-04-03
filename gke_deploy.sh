#!/bin/bash
# gke_deploy.sh - GKE deployment with step-by-step or full deploy

set -e

LOG_DIR="output/deploy-logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/gke_deploy_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

PROJECT_ID="alpine-realm-485704-p5"
BASE_URI="us-west1-docker.pkg.dev/$PROJECT_ID/cloud-run-source-deploy/fraud-detect-api-bucket"
CONTAINER_NAME="fraud-container-api"
# REGION="us-west1"
ZONE="us-west1-a"
NUM_NODES="1"
MACHINE_TYPE="e2-medium"
DEFAULT_IMAGE="$BASE_URI@sha256:ecddcb93be4e502603a406438c27c4e007726a6fa89bd2bbb3c8cb2be6c8ac4c"

now_ms() { python3 -c "import time; print(int(time.time() * 1000))"; }
elapsed() {
  local start=$1 end=$2
  python3 -c "print(f'{($end - $start) / 1000:.2f}s')"
}

step_create_gke() {
  echo ""
  echo "Step 1 - Creating GKE cluster: ${CONTAINER_NAME}"
  START=$(now_ms)

  gcloud container clusters create "$CONTAINER_NAME" \
    --project "$PROJECT_ID" \
    --zone "$ZONE" \
    --num-nodes "$NUM_NODES" \
    --machine-type "$MACHINE_TYPE" \
    --scopes "storage-ro,cloud-platform" \
    --quiet

  gcloud container clusters get-credentials "$CONTAINER_NAME" \
    --zone "$ZONE" \
    --project "$PROJECT_ID"

  END=$(now_ms)
  echo ""
  echo "--------------------------------"
  echo "GKE ready: ${CONTAINER_NAME}"
  echo "Time: $(elapsed ${START} ${END})"
  echo "--------------------------------"
}

step_image() {
  echo ""
  echo "Step 2 - Image setup"
  echo "  1) Use existing image"
  echo "  2) Build and push new image"
  read -p "  Choose (default 1): " IMG_CHOICE
  IMG_CHOICE=${IMG_CHOICE:-1}

  START=$(now_ms)

  if [ "${IMG_CHOICE}" = "2" ]; then
    read -p "  Tag (optional, press Enter to skip): " USER_TAG
    
    if [ -z "${USER_TAG}" ]; then
      IMAGE="${BASE_URI}"
    else
      IMAGE="${BASE_URI}:${USER_TAG}"
    fi

    echo "  Building: ${IMAGE}"
    docker build -t "${IMAGE}" .
    
    echo "  Pushing: ${IMAGE}"
    docker push "${IMAGE}"
  else
    read -p "  Image (default latest bucket image): " CUSTOM_IMAGE
    IMAGE="${CUSTOM_IMAGE:-${DEFAULT_IMAGE}}"
  fi

  # Update deployment.yaml with chosen image
  sed -i '' "s|image:.*|image: ${IMAGE}|" k8s/deployment.yaml

  END=$(now_ms)
  echo ""
  echo "--------------------------------"
  echo "  Image: ${IMAGE}"
  echo "  Time: $(elapsed ${START} ${END})"
  echo "--------------------------------"
}

step_deploy() {
  echo ""
  echo "Step 3 - Deploy to GKE"
  START=$(now_ms)

  kubectl apply -f k8s/deployment.yaml
  kubectl apply -f k8s/service.yaml

  echo "  Waiting for pod to be ready"
  kubectl rollout status deployment/fraud-api --timeout=300s

  echo "  Waiting for external IP"
  EXTERNAL_IP=""
  while [ -z "${EXTERNAL_IP}" ]; do
    EXTERNAL_IP=$(kubectl get service fraud-api \
      --output jsonpath='{.status.loadBalancer.ingress[0].ip}' 2>/dev/null)
    [ -z "${EXTERNAL_IP}" ] && sleep 5
  done

  END=$(now_ms)

  echo ""
  echo "--------------------------------"
  echo "  External IP: ${EXTERNAL_IP}"
  echo "  Time: $(elapsed ${START} ${END})"
  echo "--------------------------------"

  echo ""
  echo "  Testing /health (retrying until ready)..."
  HEALTH_RESPONSE=""
  until [ -n "$HEALTH_RESPONSE" ]; do
    HEALTH_RESPONSE=$(curl -s --max-time 5 http://${EXTERNAL_IP}/health)
    [ -z "$HEALTH_RESPONSE" ] && echo "  Still waiting..." && sleep 5
  done
  echo "  Response: $HEALTH_RESPONSE"
  echo ""
  echo "  API URL: http://${EXTERNAL_IP}"
}

# ─────────────────────────────────────────
# Main Menu
# ─────────────────────────────────────────
echo "================================================"
echo "  GKE Fraud API Deployment"
echo "  Project : $PROJECT_ID"
echo "  container-api : $CONTAINER_NAME"
echo "  Region  : $ZONE"
echo "================================================"
echo ""
echo "  1) Create GKE cluster"
echo "  2) Image setup"
echo "  3) Deploy"
echo "  4) Full deployment (1, 2, 3)"
echo ""
read -p "Choose step (defaul 4): " CHOICE
CHOICE=${CHOICE:-4}

TOTAL_START=$(now_ms)

case $CHOICE in
  1) step_create_gke ;;
  2) step_image ;;
  3) step_deploy ;;
  4)
    step_create_gke
    step_image
    step_deploy
    ;;
  *)
    echo "Invalid choice. Run the script again."
    exit 1
    ;;
esac

TOTAL_END=$(now_ms)
echo ""
echo "================================================"
echo " Total time: $(elapsed $TOTAL_START $TOTAL_END)"
echo "================================================"