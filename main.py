"""
Cloud Functions Entrypoint
==========================
Wraps the FastAPI app for Google Cloud Functions (serverless).
Cloud Functions expects a single callable that accepts a Flask-style
request object — this adapter bridges that to FastAPI/ASGI.

Deploy command:
  gcloud functions deploy fraud-detect-fn \
      --gen2 \
      --runtime python311 \
      --trigger-http \
      --allow-unauthenticated \
      --entry-point gcf_entrypoint \
      --source . \
      --region us-west1 \
      --memory 512MB \
      --timeout 60s
"""

#import functions_framework

# Google Cloud Functions Gen 2 supports ASGI directly via the functions-framework.
# Import the FastAPI app from api.py — the framework handles the rest.
#from api import app

# For Gen 2 Cloud Functions (recommended), expose the ASGI app directly:
# The functions-framework picks up `app` automatically if named `app`.

# For Gen 1 (HTTP trigger, Flask-based), use the adapter below instead:
#from mangum import Mangum
#gcf_entrypoint = Mangum(app, lifespan="off")

import os
import joblib
import asyncio
import functions_framework
from google.cloud import storage
from api import app as asgi_app

_model = None
_scaler = None

def _load_model_from_gcs():
    global _model, _scaler
    if _model is not None:
        return  # warm request, skip

    client = storage.Client()
    bucket = client.bucket(os.environ["MODEL_BUCKET"])

    for env_key, tmp_path in [
        ("MODEL_PATH",  "/tmp/model.joblib"),
        ("SCALER_PATH", "/tmp/scaler.joblib"),
    ]:
        bucket.blob(os.environ[env_key]).download_to_filename(tmp_path)

    _model = joblib.load("/tmp/model.joblib")
    _scaler = joblib.load("/tmp/scaler.joblib")

@functions_framework.http
def gcf_entrypoint(request):
    _load_model_from_gcs()
    body = request.get_data()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": request.method,
        "headers": [(k.lower().encode(), v.encode()) for k, v in request.headers.items()],
        "path": request.path or "/",
        "query_string": request.query_string if isinstance(request.query_string, bytes) else request.query_string.encode(),
        "root_path": "",
        "scheme": "https",
        "server": ("localhost", 8080),
    }
    response = {"status": 200, "headers": [], "body": b""}

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            response["status"] = message["status"]
            response["headers"] = message.get("headers", [])
        elif message["type"] == "http.response.body":
            response["body"] += message.get("body", b"")

    asyncio.new_event_loop().run_until_complete(asgi_app(scope, receive, send))

    from flask import Response
    headers = {k.decode(): v.decode() for k, v in response["headers"]}
    return Response(response["body"], status=response["status"], headers=headers)