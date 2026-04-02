#!/bin/bash
# Mac container deploy

echo "Starting deployment"
START=$(python3 -c "import time; print(int(time.time() * 1000))")

gcloud run deploy fraud-detect-api-bucket \
  --source . \
  --allow-unauthenticated \
  --region us-west1 \
  --memory 1Gi \
  --max-instances 10 \
  --concurrency 10 \
  --set-env-vars MODEL_BUCKET=fraud-model-files

END=$(python3 -c "import time; print(int(time.time() * 1000))")

ELAPSED=$(( END - START ))
SECONDS_ELAPSED=$(python3 -c "print(f'{$ELAPSED / 1000:.2f}')")

echo ""
echo "================================"
echo "  Deployment Time: ${SECONDS_ELAPSED}s"
echo "================================"