#!/bin/bash
# serverless_deploy.sh — Cloud Functions Gen 2

echo "Starting deployment timer..."
START=$(python3 -c "import time; print(int(time.time() * 1000))")

gcloud functions deploy fraud-detect-fn-v2 \
  --gen2 \
  --runtime python311 \
  --trigger-http \
  --allow-unauthenticated \
  --entry-point gcf_entrypoint \
  --source . \
  --region us-west1 \
  --memory 512MB \
  --timeout 60s \
  --set-env-vars "MODEL_BUCKET=fraud-model-files,MODEL_BLOB=model.joblib,SCALER_BLOB=scaler.joblib,INFO_BLOB=model_info.json"

END=$(python3 -c "import time; print(int(time.time() * 1000))")

ELAPSED=$(( END - START ))
SECONDS_ELAPSED=$(python3 -c "print(f'{$ELAPSED / 1000:.2f}')")

echo ""
echo "================================"
echo "  Deployment Time: ${SECONDS_ELAPSED}s"
echo "================================"