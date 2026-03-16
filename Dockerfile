# Dockerfile — Cloud Run (Containerized Deployment)
# ===================================================
# Builds a minimal production image for the fraud detection API.
# Deployed to Google Cloud Run.
#
# Build:
#   docker build -t fraud-detect-api .
#
# Run locally:
#   docker run -p 8080:8080 fraud-detect-api
#
# Deploy to Cloud Run:
#   gcloud run deploy fraud-detect-api \
#     --image gcr.io/YOUR_PROJECT_ID/fraud-detect-api \
#     --platform managed \
#     --allow-unauthenticated \
#     --region us-central1 \
#     --memory 512Mi \
#     --concurrency 80

FROM python:3.11-slim

# Keeps Python from generating .pyc files and enables stdout logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (layer cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model artifacts and application code
COPY model.joblib  .
COPY scaler.joblib .
COPY model_info.json .
COPY api.py        .

# Cloud Run injects PORT env var (default 8080)
ENV PORT=8080

EXPOSE 8080

# Use uvicorn with a single worker — Cloud Run scales via instances, not workers
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
