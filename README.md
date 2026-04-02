# Credit Card Fraud Detection - Cloud Deployment
## Containerized vs. Serverless Evaluation Project

---

## Project Structure

```
├── output/             # Testing output in HTML
├── train_model.py      # Train the Random Forest model
├── api.py              # FastAPI inference application (shared by both deployments)
├── main.py             # Cloud Functions entrypoint
├── Dockerfile          # Cloud Run container definition
├── test_api.py         # Load testing and evaluation script
├── requirements.txt    # Python dependencies
├── model.joblib        # Generated after training
├── scaler.joblib       # Generated after training
└── model_info.json     # Generated after training
```
---
## Prerequisite

Make sure you download `creditcard.csv` from the Google Drive (file is too large for git).

---

## Step 1 - Train the Model

```bash
conda create -n fraud-detection python=3.11
conda activate fraud-detection
pip install -r requirements.txt
python train_model.py --data creditcard.csv --output .
```

This produces `model.joblib`, `scaler.joblib`, and `model_info.json` in the current directory.

---

## Step 2 - Test Locally

```bash
uvicorn api:app --host 0.0.0.0 --port 8080
```

Then in another terminal:
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"Time":406.0,"Amount":29.99,"V1":-1.36,"V2":-0.07,"V3":2.54,"V4":1.38,"V5":-0.34,"V6":0.46,"V7":0.24,"V8":0.10,"V9":0.36,"V10":0.09,"V11":-0.55,"V12":-0.62,"V13":-0.99,"V14":-0.31,"V15":1.47,"V16":-0.47,"V17":0.21,"V18":0.03,"V19":0.40,"V20":0.25,"V21":-0.02,"V22":0.28,"V23":-0.11,"V24":0.07,"V25":0.13,"V26":-0.19,"V27":0.13,"V28":-0.02}'
```

Container local test commands
* Need to generate `model.jobib` before starting Docker
```bash
docker build -t fraud-api .
docker image
docker run -p 8080:8080 fraud-api

# Container local test command with bucket for model
docker run -p 8080:8080 \
  -e MODEL_BUCKET=fraud-model-files \
  -e GOOGLE_CLOUD_PROJECT=alpine-realm-485704-p5 \
  -e GOOGLE_APPLICATION_CREDENTIALS=/tmp/adc.json \
  -v "/Users/nina/.config/gcloud/application_default_credentials.json":/tmp/adc.json:ro \
  fraud-api
```

---

## Step 3A - Deploy to Cloud Run (Containerized)
Install google clout cli
```bash
brew install --cask google-cloud-sdk 
```

```bash
# Authenticate
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# Enable GCP services. Build and push the Docker image
gcloud services enable cloudbuild.googleapis.com run.googleapis.com
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/fraud-detect-api

# Control what gets uploaded to Cloud Build make sure all required files are uploaded and unnecessary files are not.
echo '.git' > .gcloudignore
echo '!model.joblib' >> .gcloudignore

# Deploy to Cloud Run
gcloud run deploy fraud-detect-api \
  --source . \
  --allow-unauthenticated \
  --region us-west1 \
  --memory 1Gi \
  --max-instances 10 \
  --concurrency 10
```

### Container Choice:
* Concurrency 10 - Default 80. Standard Python and scikit-learn models process requests one at a time (single-threaded). If 80 requests hit one container simultaneously, 79 of them would be stuck in line waiting for the CPU. The load-test would report massive latency delays. By dropping it to 10 forces Google Cloud to spin up a new container much earlier when traffic spikes, keeping the API responsive.
* Max Instance 10 - Default 100. The "Why": To run an automated script to hammer this API with traffic, Cloud Run's default behavior would be to spin up dozens or hundreds of servers instantly to handle the load. Capping this at 10 puts a hard ceiling on the infrastructure. It guarantees that no matter how aggressive the test script gets, it won't accidentally burn through the credits.
* Memory 1Gi - Default 512Mi. Machine learning models are memory-hungry. When the container starts, it has to load the entire operating system, the FastAPI framework, and unpack the serialized joblib Random Forest model entirely into RAM. 512 Megabytes is dangerously close to the limit and often causes "Out of Memory" (OOM) crashes during inference. 1 Gigabyte gives the API plenty of breathing room to process incoming transaction data. 
* Closest region us-west1 - Network latency—the physical time it takes for a signal to travel across fiber optic cables—can skew benchmark results. If the testing script runs on a laptop in California, but the API is in Virginia (us-east4), every request takes an extra 60+ milliseconds just traveling across the country. Deploying to us-west1 (Oregon) ensures the API is geographically close to Vancouver, meaning the benchmark will accurately measure the processing time of the model rather than internet travel time.

### Pause instance
```bash
gcloud run services update fraud-detect-api \
  --scaling=0 \
  --region us-west1
```

### Resume Instance
```bash
gcloud run services update fraud-detect-api \
  --scaling=auto \
  --max-instances 10 \
  --region us-west1
```

### 
---

## Step 3B - Deploy to Cloud Functions (Serverless)

```bash
gcloud functions deploy fraud-detect-fn \
  --gen2 \
  --runtime python311 \
  --trigger-http \
  --allow-unauthenticated \
  --entry-point app \
  --source . \
  --region us-central1 \
  --memory 512MB \
  --timeout 60s
```

Note the deployed URL - you'll use it in the test script.

---

## Step 4 - Run the Evaluation Script

```bash
pip install requests   # if not already installed

python test_api.py \
  --container  https://YOUR_CLOUD_RUN_URL \
  --serverless https://YOUR_CLOUD_FUNCTION_URL \
  --requests   200 \
  --concurrency 10
```

Results are printed to stdout and saved to `test_results.json`.

### Cold-start test only:
```bash
python test_api.py \
  --container  https://YOUR_CLOUD_RUN_URL \
  --serverless https://YOUR_CLOUD_FUNCTION_URL \
  --cold-start-only
```

---

## Metrics Collected

| Metric | Description |
|---|---|
| Per-request latency | Mean, p50, p95, p99 in ms |
| Cold-start latency | First request after idle period |
| Warm-start latency | Second request immediately after |
| Throughput | Requests per second under concurrent load |
| Operational overhead | Noted manually (deployment steps, config complexity) |
| Cost approximation | Based on GCP pricing for invocations vs. instance-hours |

---

## Notes

- SMOTE is applied only to the training set (after train/test split) to avoid data leakage.
- The same `api.py` file is used in both deployments - only the entrypoint differs.
- `model.joblib` must be included in both the Docker image and the Cloud Functions source upload.
- For cold-start testing, Cloud Functions instances typically recycle after 5–15 minutes of inactivity.
