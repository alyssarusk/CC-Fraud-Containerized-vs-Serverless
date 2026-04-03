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
* Closest region us-west1 - Network latency-the physical time it takes for a signal to travel across fiber optic cables-can skew benchmark results. If the testing script runs on a laptop in California, but the API is in Virginia (us-east4), every request takes an extra 60+ milliseconds just traveling across the country. Deploying to us-west1 (Oregon) ensures the API is geographically close to Vancouver, meaning the benchmark will accurately measure the processing time of the model rather than internet travel time.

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

## Step 3B - Deploy to GKE (Containerized on Kubernetes)

### Prerequisites

**Install kubectl:**
```bash
gcloud components install kubectl
kubectl version --client
```

**Enable the Kubernetes Engine API** (required on first use - will get a 403 error without this):
```bash
gcloud services enable container.googleapis.com --project YOUR_PROJECT_ID
```
Wait about 1 minute after enabling before proceeding.

**Authenticate Docker with Artifact Registry** (required if pushing a new image - will get an unauthenticated error otherwise):
```bash
gcloud auth configure-docker us-west1-docker.pkg.dev
```

If the push gets stuck on `Waiting` after authenticating, the layers are failing to upload. Try:
1. Check you are not on a VPN or restricted network
2. Restart Docker Desktop and push again

**Create default VPC network** (required - will get a 400 error if missing):
```bash
gcloud compute networks create default \
  --project YOUR_PROJECT_ID \
  --subnet-mode auto
```

### GKE Cluster Configuration
* **Zone `us-west1-a`** - A zone is a specific data center within a region. Using a single zone (instead of `--region`) creates a zonal cluster which is simpler and cheaper for benchmarking. `us-west1-a` keeps it geographically close to Vancouver for accurate latency measurements, same reasoning as Cloud Run.
* **Num nodes `1`** - One node means one VM running in the cluster. For benchmarking a single API this is enough - Kubernetes will schedule the pod on that node. More nodes would be needed for high availability in production.
* **Machine type `e2-medium`** - 2 vCPU, 4GB RAM. Both `e2-micro` (1GB) and `e2-small` (2GB) are not viable for GKE. System pods alone (konnectivity-agent, metrics-server, event-exporter, gmp-operator, etc.) consume ~80% CPU and ~78% memory on an e2-small node, leaving only ~300MB RAM - not enough to schedule the fraud-api pod even with conservative resource requests. `e2-medium` with 4GB gives enough headroom after system pods for the app to run.
* **Scopes `storage-ro,cloud-platform`** - Grants the GKE nodes permission to read from Google Cloud Storage. Required because `api.py` pulls `model.joblib`, `scaler.joblib`, and `model_info.json` from the GCS bucket at startup. Without `storage-ro` the model download would get a 403 permission error.

### Kubernetes Manifest Configuration

**Replicas**
Set to `replicas: 1` intentionally for fair comparison. Cloud Run and Cloud Functions both start from a single instance and scale up from there. Running multiple replicas in GKE would distribute load across pods and artificially lower latency compared to the other two deployments. Using 1 replica means all three deployments start from the same baseline - one instance, one model loaded in memory, handling requests one at a time - so the benchmark reflects the platform differences, not the scaling configuration.

**Resource requests vs limits**
Kubernetes has two separate resource settings that do different things:
- **Requests (`512Mi`, `100m` CPU)** - the minimum guaranteed resources used by the scheduler to decide which node can fit the pod. Set very conservatively because GKE system pods alone consume ~80% of the node's allocatable CPU (~753m out of ~940m on e2-medium), leaving only ~190m free. A request of `250m` was tried and still failed — `100m` is the working value. Memory request of `512Mi` fits because e2-medium has 4GB giving more headroom there
- **Limits (`1Gi`, `1000m` CPU)** - the hard ceiling. The pod can burst up to 1Gi when loading the model from GCS on cold start, but gets OOM-killed if it exceeds it. This gives the API breathing room during the expensive startup phase without over-reserving the node

**LoadBalancer**
`type: LoadBalancer` provisions a real GCP Cloud Load Balancer with a public external IP. This is the simplest way to expose a GKE service publicly but it is not free - GCP charges for the load balancer resource even when idle. For a short benchmarking project this is fine, but remember to delete the service (or the whole cluster) when done to avoid ongoing charges. An alternative for production would be an `Ingress` with a single load balancer shared across multiple services.

**Readiness Probe**
The readiness probe tells Kubernetes whether the pod is ready to receive traffic. Without it, Kubernetes would send requests to a pod the moment the container starts - before uvicorn has fully started up and before the model has loaded from GCS, causing requests to fail. The probe works by hitting `/health` on a schedule:
- `initialDelaySeconds: 10` - wait 10 seconds after container start before the first check, giving uvicorn time to bind to the port
- `periodSeconds: 30` - check every 30 seconds after that. Set to 30 (not the default 5) to reduce background noise during load testing - at 5s it fires 12 times per minute which shows up as constant traffic in logs and can skew latency measurements
- `timeoutSeconds: 5` - how long to wait for a response before marking the probe as failed. The default is 1 second which is too short for a CPU-throttled pod (100m CPU request) - the pod responds to `/health` fine but under throttling it can take more than 1s, causing the probe to fail even though the pod is healthy

During a rolling update (`kubectl apply`), Kubernetes also uses the readiness probe to know when the new pod is healthy before it terminates the old one - this is what enables zero-downtime redeploys. To update the config just run `kubectl apply -f k8s/deployment.yaml`, no delete needed.

### Deploy Steps

**Step 1 - Create cluster:**
```bash
gcloud container clusters create fraud-container-api \
  --project alpine-realm-485704-p5 \
  --zone us-west1-a \
  --num-nodes 1 \
  --machine-type e2-small \
  --scopes "storage-ro,cloud-platform"

gcloud container clusters get-credentials fraud-container-api \
  --region us-west1 \
  --project alpine-realm-485704-p5
```

**Step 2 - Use existing image from Artifact Registry** (no rebuild needed if code hasn't changed):
```bash
# List available images
gcloud artifacts docker images list us-west1-docker.pkg.dev/YOUR_PROJECT_ID/cloud-run-source-deploy
```

Update `k8s/deployment.yaml` with the image digest you want to use.

**Step 3 - Deploy:**
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

# Watch pod come up
kubectl rollout status deployment/fraud-api --timeout=300s

# Get external IP
kubectl get service fraud-api
```

**Step 4 - Test:**
```bash
curl http://<EXTERNAL-IP>/health
curl http://<EXTERNAL-IP>/startup-info
curl -X POST http://<EXTERNAL-IP>/predict \
  -H "Content-Type: application/json" \
  -d '{"Time":406.0,"Amount":29.99,"V1":-1.36,"V2":-0.07,"V3":2.54,"V4":1.38,"V5":-0.34,"V6":0.46,"V7":0.24,"V8":0.10,"V9":0.36,"V10":0.09,"V11":-0.55,"V12":-0.62,"V13":-0.99,"V14":-0.31,"V15":1.47,"V16":-0.47,"V17":0.21,"V18":0.03,"V19":0.40,"V20":0.25,"V21":-0.02,"V22":0.28,"V23":-0.11,"V24":0.07,"V25":0.13,"V26":-0.19,"V27":0.13,"V28":-0.02}'
```

---

## Step 3C - Deploy to Cloud Functions (Serverless)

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
