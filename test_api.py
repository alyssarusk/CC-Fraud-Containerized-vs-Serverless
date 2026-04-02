#!/usr/bin/env python3
"""
=============================================================================
  Fraud Detection API - Performance Tester
  Project : Credit Card Fraud Detection - Container vs Serverless Comparison
=============================================================================

Endpoints tested (from api.py):
  GET  /health           - liveness check
  GET  /model-info       - model metadata
  GET  /startup-info     - GCS fetch time breakdown
  POST /predict          - single transaction inference
  POST /predict-batch    - batch inference

Features
--------
  * Fixed reference payload (Kaggle sample) for comparable runs
  * Optional real-dataset payloads from creditcard.csv
  * Health check + model-info printed at start of each endpoint
  * Warm-up phase to prime connections (results discarded)
  * Cold-start detection - first-request latency + warm follow-up
  * /startup-info fetch after cold-start (GCS vs infrastructure breakdown)
  * Sequential baseline test (/predict)
  * Concurrent / parallel load test (/predict)
  * Batch endpoint test (/predict-batch)
  * Per-endpoint stats: avg, median, p50, p95, p99, min, max
  * Server-side inference_time_ms tracked from PredictionResponse
  * Throughput (req/s) measurement
  * ASCII latency histogram
  * Side-by-side comparison table
  * HTML report with charts (both-mode) or single-endpoint report
  * Exports: raw CSV + summary CSV
  * Interactive setup wizard OR plain CLI flags (--no-interactive)
  * tqdm progress bar when available; graceful degradation otherwise

Usage
-----
  # Interactive wizard (default)
  python test_api_v3.py

  # CLI - both endpoints
  python test_api_v3.py --no-interactive \\
      --container  https://fraud-detect-api-bucket-621395239828.us-west1.run.app \\
      --serverless https://us-west1-alpine-realm-485704-p5.cloudfunctions.net/fraud-detect-fn-v2 \\
      --requests 100 --concurrency 5

  # Container only, cold-start check only
  python test_api_v3.py --no-interactive --skip-serverless --cold-start-only

Dependencies
------------
  pip install requests
  pip install numpy pandas tqdm   # optional - gracefully degrade if absent
"""

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# required
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    sys.exit("ERROR: Install requests  ->  pip install requests")

# optional
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("WARNING: numpy not found - percentile stats will be approximated.\n")

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("WARNING: pandas not found - real-dataset loading disabled.\n")

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ==============================================================================
#  Configuration
# ==============================================================================

DEFAULT_ENDPOINTS: Dict[str, str] = {
    "container":  "https://fraud-detect-api-bucket-621395239828.us-west1.run.app",
    "serverless": "https://us-west1-alpine-realm-485704-p5.cloudfunctions.net/fraud-detect-fn-v2",
}

FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

REFERENCE_PAYLOAD: dict = {
    "Time": 406.0, "Amount": 29.99,
    "V1": -1.3598071, "V2": -0.0727811, "V3":  2.5363467, "V4":  1.3781552,
    "V5": -0.3383208, "V6":  0.4623878, "V7":  0.2395986, "V8":  0.0986979,
    "V9":  0.3637870, "V10": 0.0907941, "V11":-0.5515995, "V12":-0.6178009,
    "V13":-0.9913898, "V14":-0.3111694, "V15": 1.4681770, "V16":-0.4704005,
    "V17": 0.2079708, "V18": 0.0257905, "V19": 0.4039930, "V20": 0.2514121,
    "V21":-0.0183067, "V22": 0.2778375, "V23":-0.1104739, "V24": 0.0669281,
    "V25": 0.1285394, "V26":-0.1891148, "V27": 0.1335584, "V28":-0.0210530,
}

DEFAULT_BATCH_SIZE = 10


# ==============================================================================
#  Data structures
# ==============================================================================

@dataclass
class RequestResult:
    endpoint_name: str
    request_index: int
    latency_ms: float
    status_code: int
    success: bool
    mode: str = "predict"
    is_cold_start: bool = False
    error: Optional[str] = None
    response_body: Optional[dict] = None
    fraud_probability: Optional[float] = None
    inference_time_ms: Optional[float] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class EndpointSummary:
    name: str
    url: str
    total_requests: int
    successful: int
    failed: int
    success_rate: float
    latencies: List[float]
    avg_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_rps: float
    cold_start_ms: Optional[float]
    warm_start_ms: Optional[float]
    wall_time_s: float
    concurrency: int = 1
    avg_inference_ms: Optional[float] = None


# ==============================================================================
#  HTTP session factory
# ==============================================================================

def make_session(retries: int = 1) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=0.3,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["POST", "GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=50)
    session.mount("https://", adapter)
    session.mount("http://",  adapter)
    session.headers.update({"Content-Type": "application/json"})
    return session


# ==============================================================================
#  Payload generation
# ==============================================================================

def synthetic_payload() -> dict:
    return {
        "Time":   float(random.randint(0, 172800)),
        **{f"V{i}": round(random.gauss(0, 1), 6) for i in range(1, 29)},
        "Amount": round(random.expovariate(1 / 88) + 0.01, 2),
    }


def load_dataset_payloads(csv_path: str, max_samples: int = 1000) -> List[dict]:
    if not HAS_PANDAS:
        print("WARNING: pandas not available - falling back to reference payload.")
        return []
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["Class"], errors="ignore")
    df = df[FEATURE_NAMES]
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    payloads = df.to_dict(orient="records")
    print(f"  Loaded {len(payloads)} real samples from '{csv_path}'")
    return payloads


# ==============================================================================
#  Diagnostic GET endpoints
# ==============================================================================

def fetch_health(session: requests.Session, name: str, base_url: str) -> bool:
    url = base_url.rstrip("/") + "/health"
    try:
        resp = session.get(url, timeout=10)
        status = resp.json().get("status", "unknown") if resp.ok else f"HTTP {resp.status_code}"
        print(f"  [Health] {name}: {status}")
        return resp.ok
    except Exception as e:
        print(f"  [Health] {name}: FAILED - {e}")
        return False


def fetch_model_info(session: requests.Session, name: str, base_url: str) -> dict:
    url = base_url.rstrip("/") + "/model-info"
    try:
        resp = session.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        print(f"\n  [Model Info] {name}")
        for k, v in data.items():
            if not isinstance(v, (list, dict)):
                print(f"    {k:<28}: {v}")
        return data
    except Exception as e:
        print(f"\n  [Model Info] {name} - could not retrieve: {e}")
        return {}


def fetch_startup_info(session: requests.Session, name: str, base_url: str) -> dict:
    """Calls /startup-info right after cold-start to break down GCS fetch vs infra init."""
    url = base_url.rstrip("/") + "/startup-info"
    try:
        resp = session.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        print(f"\n  [Startup Info] {name}")
        print(f"    Model source       : {data.get('model_source', 'N/A')}")
        print(f"    GCS artifact fetch : {data.get('artifact_fetch_time_ms', 'N/A')} ms")
        print(f"    Feature count      : {data.get('feature_count', 'N/A')}")
        return data
    except Exception as e:
        print(f"\n  [Startup Info] {name} - could not retrieve: {e}")
        return {}


# ==============================================================================
#  Single request worker
# ==============================================================================

def send_request(
    session: requests.Session,
    endpoint_name: str,
    url: str,
    payload: dict,
    request_index: int,
    timeout: int = 30,
    is_cold_start: bool = False,
    mode: str = "predict",
) -> RequestResult:
    start = time.perf_counter()
    try:
        resp = session.post(url, json=payload, timeout=timeout)
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            body = resp.json()
        except Exception:
            body = {"raw": resp.text}
        return RequestResult(
            endpoint_name=endpoint_name,
            request_index=request_index,
            latency_ms=latency_ms,
            status_code=resp.status_code,
            success=(200 <= resp.status_code < 300),
            mode=mode,
            is_cold_start=is_cold_start,
            response_body=body,
            fraud_probability=body.get("fraud_probability") if resp.ok else None,
            inference_time_ms=body.get("inference_time_ms") if resp.ok else None,
        )
    except requests.exceptions.Timeout:
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(
            endpoint_name=endpoint_name, request_index=request_index,
            latency_ms=latency_ms, status_code=0, success=False,
            mode=mode, is_cold_start=is_cold_start, error="Timeout",
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(
            endpoint_name=endpoint_name, request_index=request_index,
            latency_ms=latency_ms, status_code=0, success=False,
            mode=mode, is_cold_start=is_cold_start, error=str(exc),
        )


# ==============================================================================
#  Warm-up
# ==============================================================================

def warm_up(session, endpoint_name, base_url, payloads, n=0, timeout=45):
    url = base_url.rstrip("/") + "/predict"
    print(f"  -> Warming up '{endpoint_name}' ({n} requests, results discarded)...")
    for i in range(n):
        send_request(session, endpoint_name, url, payloads[i % len(payloads)], -1, timeout=timeout)
    print(f"  -> Warm-up complete.")


# ==============================================================================
#  Cold-start measurement
# ==============================================================================

def measure_cold_start(session, endpoint_name, base_url, payloads, timeout=60):
    """Two back-to-back requests: cold then warm. Returns (cold_result, warm_result)."""
    url = base_url.rstrip("/") + "/predict"
    print(f"  -> Measuring cold start for '{endpoint_name}'...")
    cold = send_request(session, endpoint_name, url, payloads[0], 0,
                        timeout=timeout, is_cold_start=True)
    cold_label = f"{cold.latency_ms:.1f} ms" if cold.success else f"FAILED ({cold.error})"
    print(f"     Cold-start latency : {cold_label}")
    warm = send_request(session, endpoint_name, url,
                        payloads[1 % len(payloads)], 1, timeout=timeout)
    print(f"     Warm follow-up     : {warm.latency_ms:.1f} ms")
    return cold, warm


# ==============================================================================
#  Load tests
# ==============================================================================

def run_sequential(session, endpoint_name, base_url, payloads, n_requests, timeout):
    url = base_url.rstrip("/") + "/predict"
    results: List[RequestResult] = []
    t_start = time.perf_counter()
    iterator = range(n_requests)
    if HAS_TQDM:
        iterator = tqdm(iterator, desc=f"  Sequential '{endpoint_name}'", unit="req")
    for i in iterator:
        results.append(send_request(session, endpoint_name, url,
                                    payloads[i % len(payloads)], i, timeout))
        if not HAS_TQDM and (i + 1) % 20 == 0:
            print(f"    {i+1}/{n_requests} done...")
    return results, time.perf_counter() - t_start


def run_concurrent(session, endpoint_name, base_url, payloads, n_requests, concurrency, timeout):
    url = base_url.rstrip("/") + "/predict"
    results: List[RequestResult] = []
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        iterator = range(n_requests)
        if HAS_TQDM:
            iterator = tqdm(iterator, desc=f"  Concurrent '{endpoint_name}'", unit="req")
        futures = [
            pool.submit(send_request, session, endpoint_name, url,
                        payloads[i % len(payloads)], i, timeout, False)
            for i in iterator
        ]
        for future in as_completed(futures):
            results.append(future.result())
    return results, time.perf_counter() - t_start


def run_batch_test(session, endpoint_name, base_url, payloads, n_requests, batch_size, timeout):
    """Send n_requests to /predict-batch, each containing batch_size transactions."""
    url = base_url.rstrip("/") + "/predict-batch"
    results: List[RequestResult] = []
    t_start = time.perf_counter()
    iterator = range(n_requests)
    if HAS_TQDM:
        iterator = tqdm(iterator, desc=f"  Batch '{endpoint_name}'", unit="req")
    for i in iterator:
        batch_payload = {
            "transactions": [
                payloads[(i * batch_size + j) % len(payloads)]
                for j in range(batch_size)
            ]
        }
        results.append(send_request(session, endpoint_name, url,
                                    batch_payload, i, timeout, mode="batch"))
        if not HAS_TQDM and (i + 1) % 10 == 0:
            print(f"    {i+1}/{n_requests} done...")
    return results, time.perf_counter() - t_start


# ==============================================================================
#  Statistics
# ==============================================================================

def pct(data: List[float], p: float) -> float:
    if not data:
        return 0.0
    if HAS_NUMPY:
        return float(np.percentile(data, p))
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    lo = int(k)
    hi = lo + 1
    if hi >= len(sorted_data):
        return sorted_data[-1]
    return sorted_data[lo] + (k - lo) * (sorted_data[hi] - sorted_data[lo])


def summarise(results, wall_time_s, name, url, cold_result=None, warm_result=None, concurrency=1):
    warm_results = [r for r in results if r.success and not r.is_cold_start]
    all_success  = [r for r in results if r.success]
    latencies    = [r.latency_ms for r in warm_results]
    cold_ms = cold_result.latency_ms if (cold_result and cold_result.success) else None
    warm_ms = warm_result.latency_ms if (warm_result and warm_result.success) else None
    if latencies:
        avg    = statistics.mean(latencies)
        median = statistics.median(latencies)
        mn     = min(latencies)
        mx     = max(latencies)
        p50    = pct(latencies, 50)
        p95    = pct(latencies, 95)
        p99    = pct(latencies, 99)
    else:
        avg = median = mn = mx = p50 = p95 = p99 = 0.0
    throughput = len(results) / wall_time_s if wall_time_s > 0 else 0.0
    inf_times  = [r.inference_time_ms for r in warm_results if r.inference_time_ms is not None]
    avg_inf    = statistics.mean(inf_times) if inf_times else None
    return EndpointSummary(
        name=name, url=url,
        total_requests=len(results),
        successful=len(all_success),
        failed=len(results) - len(all_success),
        success_rate=len(all_success) / len(results) * 100 if results else 0.0,
        latencies=latencies,
        avg_ms=avg, median_ms=median, min_ms=mn, max_ms=mx,
        p50_ms=p50, p95_ms=p95, p99_ms=p99,
        throughput_rps=throughput,
        cold_start_ms=cold_ms, warm_start_ms=warm_ms,
        wall_time_s=wall_time_s,
        concurrency=concurrency,
        avg_inference_ms=avg_inf,
    )


# ==============================================================================
#  ASCII Histogram
# ==============================================================================

def ascii_histogram(latencies: List[float], bins: int = 10, width: int = 40) -> str:
    if not latencies:
        return "  (no data)\n"
    mn, mx = min(latencies), max(latencies)
    if mn == mx:
        return f"  All requests: {mn:.1f} ms\n"
    bin_width = (mx - mn) / bins
    counts = [0] * bins
    for v in latencies:
        idx = min(int((v - mn) / bin_width), bins - 1)
        counts[idx] += 1
    max_count = max(counts)
    lines = []
    for i, count in enumerate(counts):
        lo  = mn + i * bin_width
        hi  = lo + bin_width
        bar = chr(9608) * int(count / max_count * width)
        lines.append(f"  {lo:7.1f}–{hi:7.1f} ms │ {bar:<{width}} {count}")
    return "\n".join(lines) + "\n"


# ==============================================================================
#  Console report
# ==============================================================================

def print_summary(summary: EndpointSummary, label: str = "", concurrency: int = 1) -> None:
    sep = "─" * 60
    tag = label or summary.name.upper()
    print(f"\n{'═' * 60}")
    print(f"  ENDPOINT: {tag}")
    print(f"{'═' * 60}")
    print(f"  Requests      : {summary.total_requests}")
    print(f"  Concurrency   : {concurrency}")
    print(f"  Successful    : {summary.successful}  ({summary.success_rate:.1f}%)")
    print(f"  Failed        : {summary.failed}")
    print(sep)
    if summary.cold_start_ms is not None:
        print(f"  Cold start    : {summary.cold_start_ms:>8.2f} ms")
    if summary.warm_start_ms is not None:
        print(f"  Warm follow-up: {summary.warm_start_ms:>8.2f} ms")
    print(sep)
    print(f"  Avg latency   : {summary.avg_ms:>8.2f} ms")
    print(f"  Median        : {summary.median_ms:>8.2f} ms")
    print(f"  p50           : {summary.p50_ms:>8.2f} ms")
    print(f"  p95           : {summary.p95_ms:>8.2f} ms")
    print(f"  p99           : {summary.p99_ms:>8.2f} ms")
    print(f"  Min           : {summary.min_ms:>8.2f} ms")
    print(f"  Max           : {summary.max_ms:>8.2f} ms")
    if summary.avg_inference_ms is not None:
        print(f"  Avg inference : {summary.avg_inference_ms:>8.2f} ms  (server-side)")
    print(sep)
    print(f"  Throughput    : {summary.throughput_rps:>8.2f} req/s")
    print(f"  Wall time     : {summary.wall_time_s:>8.2f} s")
    print(f"\n  Latency Distribution:")
    print(ascii_histogram(summary.latencies))


def print_comparison(seq_summaries, conc_summaries):
    if not seq_summaries:
        return
    print(f"\n{'=' * 72}")
    print("  ARCHITECTURE COMPARISON")
    print(f"{'=' * 72}")

    def _best(values, lower=True):
        if len(set(round(v, 6) for v in values)) == 1:
            return ["  "] * len(values)
        best = min(values) if lower else max(values)
        return [" ✓" if abs(v - best) < 1e-9 else "  " for v in values]

    def _row(label, values, lower=True):
        m = _best(values, lower)
        cols = "".join(f"{v:>12.2f}{mk}" for v, mk in zip(values, m))
        print(f"  {label:<32}{cols}")

    names  = [s.name for s in seq_summaries]
    header = f"  {'Metric':<32}" + "".join(f"{n:>14}" for n in names)
    print(header)
    print("  " + "-" * (32 + 14 * len(names)))
    print("\n  -- Sequential --")
    _row("Avg latency (ms)",   [s.avg_ms         for s in seq_summaries])
    _row("p50 latency (ms)",   [s.p50_ms         for s in seq_summaries])
    _row("p95 latency (ms)",   [s.p95_ms         for s in seq_summaries])
    _row("p99 latency (ms)",   [s.p99_ms         for s in seq_summaries])
    _row("Throughput (req/s)", [s.throughput_rps for s in seq_summaries], False)
    if conc_summaries:
        print("\n  -- Concurrent --")
        _row("Avg latency (ms)",   [s.avg_ms         for s in conc_summaries])
        _row("p50 latency (ms)",   [s.p50_ms         for s in conc_summaries])
        _row("p95 latency (ms)",   [s.p95_ms         for s in conc_summaries])
        _row("p99 latency (ms)",   [s.p99_ms         for s in conc_summaries])
        _row("Throughput (req/s)", [s.throughput_rps for s in conc_summaries], False)
    print("\n  -- Cold Start --")
    _row("Cold-start (ms)",     [s.cold_start_ms or 0 for s in seq_summaries])
    _row("Warm follow-up (ms)", [s.warm_start_ms or 0 for s in seq_summaries])
    print(f"\n  (✓ = better value)\n{'=' * 72}\n")


# ==============================================================================
#  HTML report
# ==============================================================================

METRIC_COLORS = [
    "#4e79a7","#f28e2b","#e15759","#76b7b2","#59a14f",
    "#edc948","#b07aa1","#ff9da7","#9c755f","#bab0ac",
    "#d37295","#fabfd2","#8cd17d","#b6992d",
]
ENDPOINT_COLORS = ["#4e79a7","#f28e2b","#e15759","#76b7b2"]
CHART_JS = "https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"

LIGHT_CSS = """
  *,*::before,*::after{box-sizing:border-box}
  body{margin:0;padding:32px;background:#f4f6fb;font-family:"Segoe UI",system-ui,sans-serif;color:#222}
  h1{font-size:1.6rem;color:#1a237e;margin-bottom:4px}
  .subtitle{margin:0 0 32px;font-size:.85rem;color:#888}
  h2{font-size:1.1rem;color:#1565c0;margin:40px 0 16px;border-bottom:2px solid #c5cae9;padding-bottom:6px}
  table{border-collapse:collapse;width:100%;min-width:540px;border-radius:10px;overflow:hidden;box-shadow:0 2px 12px #0001;background:#fff}
  th{text-align:right} th:first-child{text-align:left}
  tr:hover td{background:#e8eaf6!important}
  .legend{margin-top:12px;font-size:.8rem;color:#2e7d32}
  .charts-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:20px;margin-top:16px}
  .charts-grid--2col{grid-template-columns:repeat(2,1fr)}
  @media(max-width:700px){.charts-grid--2col{grid-template-columns:1fr}}
  .chart-card{background:#fff;border-radius:10px;padding:20px 20px 14px;box-shadow:0 2px 10px #0001}
  .chart-title{font-size:.85rem;font-weight:600;color:#333;margin:0 0 12px}
  .chart-subtitle{font-weight:400;color:#888;font-size:.78rem;margin-left:6px}
  .stats-table{border-collapse:collapse;min-width:320px;border-radius:10px;overflow:hidden;box-shadow:0 2px 12px #0001;background:#fff}
  .stats-table td{padding:10px 20px;border-bottom:1px solid #f0f0f0}
  .stats-table td:first-child{color:#1565c0;font-weight:500;width:220px}
  .stats-table td:last-child{text-align:right;font-weight:600;color:#222}
  .stats-table tr:last-child td{border-bottom:none}
"""


def _bar(cid, label, names, values, color):
    card = (f'<div class="chart-card"><h3 class="chart-title">{label}</h3>'
            f'<canvas id="{cid}" height="220"></canvas></div>\n')
    script = f"""<script>
(function(){{
  new Chart(document.getElementById('{cid}').getContext('2d'),{{
    type:'bar',
    data:{{labels:{json.dumps(names)},datasets:[{{label:'{label}',data:{json.dumps(values)},
      backgroundColor:'{color}cc',borderColor:'{color}',borderWidth:2,borderRadius:6}}]}},
    options:{{responsive:true,
      plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:c=>c.parsed.y.toFixed(2)}}}}}},
      scales:{{y:{{beginAtZero:true,grid:{{color:'#e0e0e0'}},ticks:{{color:'#555'}}}},
               x:{{grid:{{display:false}},ticks:{{color:'#333',font:{{weight:'600'}}}}}}}}}}
  }});
}})();
</script>
"""
    return card, script


def _line(cid, name, latencies, color):
    lats = latencies if len(latencies) <= 500 else latencies[::len(latencies)//500]
    avg_val = round(sum(lats)/len(lats), 2) if lats else 0
    card = (f'<div class="chart-card"><h3 class="chart-title">{name}'
            f'<span class="chart-subtitle"> (avg: {avg_val:.2f} ms)</span></h3>'
            f'<canvas id="{cid}" height="180"></canvas></div>\n')
    script = f"""<script>
(function(){{
  new Chart(document.getElementById('{cid}').getContext('2d'),{{
    type:'line',
    data:{{labels:{json.dumps(list(range(1,len(lats)+1)))},
           datasets:[{{label:'Latency (ms)',data:{json.dumps([round(v,2) for v in lats])},
             borderColor:'{color}',backgroundColor:'{color}22',
             borderWidth:1.5,pointRadius:0,tension:0.3,fill:true}}]}},
    options:{{responsive:true,animation:false,
      plugins:{{legend:{{display:false}},
        tooltip:{{mode:'index',intersect:false,
          callbacks:{{label:c=>'Latency: '+c.parsed.y.toFixed(2)+' ms'}}}}}},
      scales:{{y:{{beginAtZero:false,grid:{{color:'#e0e0e0'}},ticks:{{color:'#555'}},
                   title:{{display:true,text:'ms',color:'#888'}}}},
               x:{{grid:{{display:false}},ticks:{{color:'#999',maxTicksLimit:20}},
                   title:{{display:true,text:'Request #',color:'#888'}}}}}}}}
  }});
}})();
</script>
"""
    return card, script


METRICS_DEF = [
    ("Total requests",      lambda s: s.total_requests,        False),
    ("Concurrency",         lambda s: s.concurrency,           False),
    ("Successful",          lambda s: s.successful,            False),
    ("Failed",              lambda s: s.failed,              True),
    ("Success rate (%)",    lambda s: s.success_rate,        False),
    ("Avg latency (ms)",    lambda s: s.avg_ms,              True),
    ("Median (ms)",         lambda s: s.median_ms,           True),
    ("p50 (ms)",            lambda s: s.p50_ms,              True),
    ("p95 (ms)",            lambda s: s.p95_ms,              True),
    ("p99 (ms)",            lambda s: s.p99_ms,              True),
    ("Min (ms)",            lambda s: s.min_ms,              True),
    ("Max (ms)",            lambda s: s.max_ms,              True),
    ("Avg inference (ms)",  lambda s: s.avg_inference_ms or 0, True),
    ("Throughput (req/s)",  lambda s: s.throughput_rps,      False),
    ("Wall time (s)",       lambda s: s.wall_time_s,         True),
    ("Cold start (ms)",     lambda s: s.cold_start_ms or 0,  True),
    ("Warm follow-up (ms)", lambda s: s.warm_start_ms or 0,  True),
]


def _build_table(summaries, section_label):
    hdr = (f'<tr><th style="padding:12px 18px;background:#e3eaf5;color:#1a237e;'
           f'font-weight:700;text-align:left;text-transform:uppercase;letter-spacing:.05em;"'
           f'>{section_label}</th>')
    for s in summaries:
        hdr += (f'<th style="padding:12px 18px;background:#e3eaf5;color:#1a237e;'
                f'font-weight:700;text-transform:uppercase;letter-spacing:.05em;">'
                f'{s.name}<br><span style="font-size:.72rem;font-weight:400;color:#555;'
                f'text-transform:none;letter-spacing:0;">{s.url}</span></th>')
    hdr += "</tr>"
    rows = ""
    for i, (label, fn, lib) in enumerate(METRICS_DEF):
        values = [fn(s) for s in summaries]
        mark = len(set(round(v,6) for v in values)) > 1
        best = (min(values) if lib else max(values)) if mark else None
        bg = "#f8f9fa" if i%2==0 else "#ffffff"
        cells = ""
        for v in values:
            is_best = mark and best is not None and abs(v-best)<1e-9
            style = "color:#2e7d32;font-weight:700;" if is_best else "color:#333;"
            tick  = " ✓" if is_best else ""
            cells += f'<td style="text-align:right;padding:10px 18px;{style}">{v:,.2f}{tick}</td>'
        rows += (f'<tr style="background:{bg};">'
                 f'<td style="padding:10px 18px;color:#1565c0;font-weight:500;">{label}</td>'
                 f'{cells}</tr>\n')
    return f"<thead>{hdr}</thead><tbody>{rows}</tbody>"


def export_comparison_html(seq_summaries, conc_summaries, path):
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    names = [s.name for s in seq_summaries]
    seq_table  = _build_table(seq_summaries,  "Metric (Sequential)")
    conc_table = _build_table(conc_summaries, "Metric (Concurrent)") if conc_summaries else ""

    bar_cards_seq = bar_scripts_seq = ""
    bar_cards_conc = bar_scripts_conc = ""
    for idx, (label, fn, _) in enumerate(METRICS_DEF):
        if label in ("Total requests","Successful","Failed","Concurrency"):
            continue
        color = METRIC_COLORS[idx % len(METRIC_COLORS)]
        seq_values = [round(fn(s),4) for s in seq_summaries]
        c, sc = _bar(f"bar_seq_{idx}", label, names, seq_values, color)
        bar_cards_seq += c; bar_scripts_seq += sc
        if conc_summaries:
            conc_values = [round(fn(s),4) for s in conc_summaries]
            c, sc = _bar(f"bar_conc_{idx}", label, names, conc_values, color)
            bar_cards_conc += c; bar_scripts_conc += sc

    seq_line_cards = seq_line_scripts = ""
    for ep_idx, s in enumerate(seq_summaries):
        color = ENDPOINT_COLORS[ep_idx % len(ENDPOINT_COLORS)]
        c, sc = _line(f"seq_line_{ep_idx}", s.name, s.latencies, color)
        seq_line_cards += c; seq_line_scripts += sc

    conc_line_cards = conc_line_scripts = ""
    for ep_idx, s in enumerate(conc_summaries):
        color = ENDPOINT_COLORS[ep_idx % len(ENDPOINT_COLORS)]
        c, sc = _line(f"conc_line_{ep_idx}", s.name, s.latencies, color)
        conc_line_cards += c; conc_line_scripts += sc

    conc_bar_section = (
        f"<h2>Metric Comparison Charts (Concurrent)</h2>"
        f"<div class=\"charts-grid\">{bar_cards_conc}</div>"
        f"{bar_scripts_conc}"
    ) if bar_cards_conc else ""

    conc_section = (f"<h2>Concurrent Results</h2><table>{conc_table}</table>"
                    "<p class='legend'>&#10003; = better value</p>") if conc_table else ""

    conc_line_section = (
        f"<h2>Per-Request Latency Fluctuation (Concurrent)</h2>"
        f"<div class=\"charts-grid charts-grid--2col\">{conc_line_cards}</div>"
        f"{conc_line_scripts}"
    ) if conc_line_cards else ""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Fraud Detection API - Comparison Report</title>
<script src="{CHART_JS}"></script>
<style>{LIGHT_CSS}</style>
</head>
<body>
<h1>Fraud Detection API - Architecture Comparison</h1>
<p class="subtitle">Generated: {ts}</p>
<h2>Sequential Results</h2>
<table>{seq_table}</table>
<p class="legend">&#10003; = better value</p>
{conc_section}
<h2>Metric Comparison Charts (Sequential)</h2>
<div class="charts-grid">{bar_cards_seq}</div>
{bar_scripts_seq}
{conc_bar_section}
<h2>Per-Request Latency Fluctuation (Sequential)</h2>
<div class="charts-grid charts-grid--2col">{seq_line_cards}</div>
{seq_line_scripts}
{conc_line_section}
</body></html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Comparison HTML -> {path}")


def export_single_html(summary, path, concurrency=1):
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lats = summary.latencies
    dist_labels, dist_values = [], []
    if lats:
        mn, mx = min(lats), max(lats)
        if mn == mx:
            dist_labels = [f"{mn:.1f} ms"]; dist_values = [len(lats)]
        else:
            bw = (mx-mn)/10; counts = [0]*10
            for v in lats:
                counts[min(int((v-mn)/bw),9)] += 1
            for i in range(10):
                dist_labels.append(f"{mn+i*bw:.1f}-{mn+(i+1)*bw:.1f}")
                dist_values.append(counts[i])
    ll = lats if len(lats)<=500 else lats[::len(lats)//500]
    cold_row = (f'<tr><td>Cold start</td><td>{summary.cold_start_ms:.2f} ms</td></tr>'
                if summary.cold_start_ms is not None else "")
    warm_row = (f'<tr><td>Warm follow-up</td><td>{summary.warm_start_ms:.2f} ms</td></tr>'
                if summary.warm_start_ms is not None else "")
    inf_row  = (f'<tr><td>Avg server inference</td><td>{summary.avg_inference_ms:.2f} ms</td></tr>'
                if summary.avg_inference_ms is not None else "")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Fraud Detection API - {summary.name} Report</title>
<script src="{CHART_JS}"></script>
<style>{LIGHT_CSS}</style>
</head>
<body>
<h1>Fraud Detection API - {summary.name.title()} Report</h1>
<p class="subtitle">Generated: {ts}</p>
<h2>Summary</h2>
<table class="stats-table">
  <tr><td>URL</td><td style="word-break:break-all;">{summary.url}</td></tr>
  <tr><td>Total requests</td><td>{summary.total_requests}</td></tr>
  <tr><td>Concurrency</td><td>{concurrency}</td></tr>
  <tr><td>Successful</td><td>{summary.successful} ({summary.success_rate:.1f}%)</td></tr>
  <tr><td>Failed</td><td>{summary.failed}</td></tr>
  {cold_row}{warm_row}
  <tr><td>Avg latency</td><td>{summary.avg_ms:.2f} ms</td></tr>
  <tr><td>Median</td><td>{summary.median_ms:.2f} ms</td></tr>
  <tr><td>p50</td><td>{summary.p50_ms:.2f} ms</td></tr>
  <tr><td>p95</td><td>{summary.p95_ms:.2f} ms</td></tr>
  <tr><td>p99</td><td>{summary.p99_ms:.2f} ms</td></tr>
  <tr><td>Min</td><td>{summary.min_ms:.2f} ms</td></tr>
  <tr><td>Max</td><td>{summary.max_ms:.2f} ms</td></tr>
  {inf_row}
  <tr><td>Throughput</td><td>{summary.throughput_rps:.2f} req/s</td></tr>
  <tr><td>Wall time</td><td>{summary.wall_time_s:.2f} s</td></tr>
</table>
<h2>Latency Charts</h2>
<div class="charts-grid charts-grid--2col">
  <div class="chart-card"><p class="chart-title">Latency Distribution</p>
    <canvas id="distChart" height="260"></canvas></div>
  <div class="chart-card"><p class="chart-title">Per-Request Latency Fluctuation</p>
    <canvas id="lineChart" height="260"></canvas></div>
</div>
<script>
(function(){{
  new Chart(document.getElementById('distChart').getContext('2d'),{{
    type:'bar',
    data:{{labels:{json.dumps(dist_labels)},datasets:[{{label:'Requests',data:{json.dumps(dist_values)},
      backgroundColor:'#4e79a7cc',borderColor:'#4e79a7',borderWidth:2,borderRadius:5}}]}},
    options:{{responsive:true,plugins:{{legend:{{display:false}},
      tooltip:{{callbacks:{{label:c=>c.parsed.y+' requests'}}}}}},
      scales:{{y:{{beginAtZero:true,grid:{{color:'#e0e0e0'}},ticks:{{color:'#555'}},
                   title:{{display:true,text:'Requests',color:'#888'}}}},
               x:{{grid:{{display:false}},ticks:{{color:'#777',maxRotation:45}},
                   title:{{display:true,text:'Latency range (ms)',color:'#888'}}}}}}}}
  }});
  new Chart(document.getElementById('lineChart').getContext('2d'),{{
    type:'line',
    data:{{labels:{json.dumps(list(range(1,len(ll)+1)))},
           datasets:[{{label:'Latency (ms)',data:{json.dumps([round(v,2) for v in ll])},
             borderColor:'#f28e2b',backgroundColor:'#f28e2b22',
             borderWidth:1.5,pointRadius:0,tension:0.3,fill:true}}]}},
    options:{{responsive:true,animation:false,
      plugins:{{legend:{{display:false}},
        tooltip:{{mode:'index',intersect:false,
          callbacks:{{label:c=>'Latency: '+c.parsed.y.toFixed(2)+' ms'}}}}}},
      scales:{{y:{{beginAtZero:false,grid:{{color:'#e0e0e0'}},ticks:{{color:'#555'}},
                   title:{{display:true,text:'ms',color:'#888'}}}},
               x:{{grid:{{display:false}},ticks:{{color:'#999',maxTicksLimit:20}},
                   title:{{display:true,text:'Request #',color:'#888'}}}}}}}}
  }});
}})();
</script>
</body></html>"""
    with open(path,"w",encoding="utf-8") as f:
        f.write(html)
    print(f"  Single HTML    -> {path}")


# ==============================================================================
#  CSV + JSON export
# ==============================================================================

def export_raw_csv(results, path):
    fieldnames = ["endpoint_name","request_index","latency_ms","status_code",
                  "success","mode","is_cold_start","fraud_probability",
                  "inference_time_ms","error","timestamp"]
    with open(path,"w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow({
                "endpoint_name":    r.endpoint_name,
                "request_index":    r.request_index,
                "latency_ms":       round(r.latency_ms,4),
                "status_code":      r.status_code,
                "success":          r.success,
                "mode":             r.mode,
                "is_cold_start":    r.is_cold_start,
                "fraud_probability": r.fraud_probability or "",
                "inference_time_ms": r.inference_time_ms or "",
                "error":            r.error or "",
                "timestamp":        round(r.timestamp,4),
            })
    print(f"  Raw CSV        -> {path}")


def export_summary_csv(summaries, path):
    fieldnames = ["endpoint","url","total_requests","successful","failed",
                  "success_rate_pct","avg_ms","median_ms","p50_ms","p95_ms",
                  "p99_ms","min_ms","max_ms","avg_inference_ms",
                  "throughput_rps","cold_start_ms","warm_start_ms","wall_time_s"]
    with open(path,"w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for s in summaries:
            w.writerow({
                "endpoint":         s.name,
                "url":              s.url,
                "total_requests":   s.total_requests,
                "successful":       s.successful,
                "failed":           s.failed,
                "success_rate_pct": round(s.success_rate,2),
                "avg_ms":           round(s.avg_ms,4),
                "median_ms":        round(s.median_ms,4),
                "p50_ms":           round(s.p50_ms,4),
                "p95_ms":           round(s.p95_ms,4),
                "p99_ms":           round(s.p99_ms,4),
                "min_ms":           round(s.min_ms,4),
                "max_ms":           round(s.max_ms,4),
                "avg_inference_ms": round(s.avg_inference_ms,4) if s.avg_inference_ms else "",
                "throughput_rps":   round(s.throughput_rps,4),
                "cold_start_ms":    round(s.cold_start_ms,4) if s.cold_start_ms else "",
                "warm_start_ms":    round(s.warm_start_ms,4) if s.warm_start_ms else "",
                "wall_time_s":      round(s.wall_time_s,4),
            })
    print(f"  Summary CSV    -> {path}")



# ==============================================================================
#  Interactive wizard helpers
# ==============================================================================

def _prompt(question, default=""):
    default_hint = f"  [default: {default}]" if default else ""
    try:
        raw = input(f"  {question}{default_hint}\n  > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\n  Aborted.")
        sys.exit(0)
    if raw.lower() in ("q","quit","exit"):
        print("\n  Aborted.")
        sys.exit(0)
    return raw if raw else default


def _prompt_int(question: str, default: int, min_val: int = 1) -> int:
    while True:
        raw = _prompt(question, str(default))
        try:
            val = int(raw)
            if val < min_val:
                print(f"  ✗  Must be >= {min_val}. Try again.")
                continue
            return val
        except ValueError:
            print("  ✗  Please enter a whole number.")


def _prompt_yn(question, default=False):
    hint = "Y/n" if default else "y/N"
    raw = _prompt(f"{question} ({hint})", "y" if default else "n").lower()
    return raw in ("y","yes")


def _divider(char: str = "─", width: int = 60) -> None:
    print("  " + char * width)


# ==============================================================================
#  Interactive wizard
# ==============================================================================

def interactive_wizard() -> dict:
    """
    Walk the user through all configuration options interactively.
    Returns a config dict equivalent to what parse_args() would produce.
    """
    print("\n" + "  " + "═" * 60)
    print("   FRAUD DETECTION API — PERFORMANCE TESTER")
    print("   Interactive Setup Wizard")
    print("  " + "═" * 60)
    print("  Press Enter to accept the [default] value for any option.\n")

    config: dict = {}

    # ── [1/8] Which endpoints to test ─────────────────────────────────────────
    _divider()
    print("  [1/8]  ENDPOINTS TO TEST\n")
    print("  Options:")
    print("    1 — Both  (container  +  serverless)")
    print("    2 — Container only  (Cloud Run)")
    print("    3 — Serverless only  (Cloud Functions)")
    while True:
        choice = _prompt("Choose an option", "1")
        if choice in ("1", "2", "3"):
            break
        print("  ✗  Enter 1, 2, or 3.")
    config["skip_container"]  = (choice == "3")
    config["skip_serverless"] = (choice == "2")

    # ── [2/8] Endpoint URLs ────────────────────────────────────────────────────
    _divider()
    print("  [2/8]  ENDPOINT URLs\n")
    if not config["skip_container"]:
        config["container"] = _prompt(
            "Container URL  (Cloud Run base URL)",
            DEFAULT_ENDPOINTS["container"],
        )
    if not config["skip_serverless"]:
        config["serverless"] = _prompt(
            "Serverless URL  (Cloud Functions base URL)",
            DEFAULT_ENDPOINTS["serverless"],
        )

    # ── [3/8] Load parameters ──────────────────────────────────────────────────
    _divider()
    print("  [3/8]  LOAD PARAMETERS\n")
    config["requests"]    = _prompt_int("Total requests per endpoint", 100)
    config["concurrency"] = _prompt_int("Concurrent threads", 10)

    # ── [4/8] Batch endpoint test ──────────────────────────────────────────────
    _divider()
    print("  [4/8]  BATCH ENDPOINT TEST  (/predict-batch)\n")
    print("  Sends multiple transactions in a single request to /predict-batch.")
    print("  Useful for measuring batch throughput vs per-request overhead.\n")
    config["run_batch"]  = _prompt_yn("Run batch endpoint test?", default=False)
    config["batch_size"] = DEFAULT_BATCH_SIZE
    if config["run_batch"]:
        config["batch_size"] = _prompt_int(
            "Transactions per batch request", DEFAULT_BATCH_SIZE)

    # ── [5/8] Warm-up ──────────────────────────────────────────────────────────
    _divider()
    print("  [5/8]  WARM-UP\n")
    print("  Warm-up sends a few requests before measurement to prime")
    print("  connections and JIT caches (results are discarded).\n")
    config["warmup"] = _prompt_int("Warm-up requests (0 to disable)", 0, min_val=0)

    # ── [6/8] Cold-start detection ─────────────────────────────────────────────
    _divider()
    print("  [6/8]  COLD-START DETECTION\n")
    print("  Measures the latency of the very first request to each endpoint")
    print("  separately — key metric for serverless comparison.")
    print("  Also calls /startup-info to break down GCS fetch vs infra init.\n")
    config["no_cold_start"]   = not _prompt_yn("Enable cold-start measurement?", default=True)
    config["cold_start_only"] = False
    if not config["no_cold_start"]:
        config["cold_start_only"] = _prompt_yn(
            "Run cold-start test only (skip load tests)?", default=False)

    # ── [7/8] Payload source ───────────────────────────────────────────────────
    _divider()
    print("  [7/8]  PAYLOAD SOURCE\n")
    print("    1 — Real dataset       (rows from creditcard.csv)  [default]")
    print("    2 — Synthetic payloads (random per-request)")
    while True:
        ds_choice = _prompt("Choose an option", "1")
        if ds_choice in ("1", "2"):
            break
        print("  ✗  Enter 1 or 2.")
    config["use_reference"] = False
    config["dataset"]       = None
    if ds_choice == "1":
        path = _prompt("Path to dataset CSV", "./Dataset/creditcard.csv")
        if os.path.isfile(path):
            config["dataset"] = path
        else:
            print(f"  WARNING: File not found: '{path}' — falling back to synthetic payloads.")

    # ── [8/8] Output ───────────────────────────────────────────────────────────
    _divider()
    print("  [8/8]  OUTPUT\n")
    config["output_dir"] = _prompt("Directory for output files", "./output")
    config["timeout"]    = _prompt_int("Per-request timeout (seconds)", 30)

    # ── Confirmation ───────────────────────────────────────────────────────────
    _divider("═")
    print("  CONFIGURATION SUMMARY\n")
    if not config["skip_container"]:
        print(f"  Container URL   : {config.get('container', '—')}")
    if not config["skip_serverless"]:
        print(f"  Serverless URL  : {config.get('serverless', '—')}")
    print(f"  Requests        : {config['requests']} per endpoint")
    print(f"  Concurrency     : {config['concurrency']} threads")
    batch_label = (f"yes (batch_size={config['batch_size']})" if config["run_batch"] else "no")
    print(f"  Batch test      : {batch_label}")
    print(f"  Warm-up         : {config['warmup']} requests")
    print(f"  Cold-start      : {'yes' if not config['no_cold_start'] else 'no'}")
    print(f"  Payload source  : {config['dataset'] or 'synthetic'}")
    print(f"  Output dir      : {config['output_dir']}")
    print(f"  Timeout         : {config['timeout']}s")
    _divider("═")

    if not _prompt_yn("\n  Start the test with these settings?", default=True):
        print("\n  Cancelled. Re-run the script to start over.\n")
        sys.exit(0)

    return config


# ==============================================================================
#  CLI
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fraud Detection API - Performance Tester",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--no-interactive",   action="store_true")
    parser.add_argument("--container",        default=DEFAULT_ENDPOINTS["container"])
    parser.add_argument("--serverless",       default=DEFAULT_ENDPOINTS["serverless"])
    parser.add_argument("--requests",  "-n",  type=int, default=100)
    parser.add_argument("--concurrency", "-c", type=int, default=5)
    parser.add_argument("--warmup",           type=int, default=0)
    parser.add_argument("--timeout",          type=int, default=30)
    parser.add_argument("--dataset",          default="./Dataset/creditcard.csv")
    parser.add_argument("--use-reference",    action="store_true")
    parser.add_argument("--no-cold-start",    action="store_true")
    parser.add_argument("--cold-start-only",  action="store_true")
    parser.add_argument("--run-batch",        action="store_true", default=False)
    parser.add_argument("--batch-size",       type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--output-dir",       default="./output")
    parser.add_argument("--skip-container",   action="store_true")
    parser.add_argument("--skip-serverless",  action="store_true")
    return parser.parse_args()


# ==============================================================================
#  Main
# ==============================================================================

def main():
    cli = parse_args()

    if cli.no_interactive:
        cfg = {
            "container":       cli.container,
            "serverless":      cli.serverless,
            "requests":        cli.requests,
            "concurrency":     cli.concurrency,
            "warmup":          cli.warmup,
            "timeout":         cli.timeout,
            "dataset":         cli.dataset,
            "use_reference":   cli.use_reference,
            "no_cold_start":   cli.no_cold_start,
            "cold_start_only": cli.cold_start_only,
            "run_batch":       cli.run_batch,
            "batch_size":      cli.batch_size,
            "output_dir":      cli.output_dir,
            "skip_container":  cli.skip_container,
            "skip_serverless": cli.skip_serverless,
        }
    else:
        cfg = interactive_wizard()

    print("\n" + "═" * 62)
    print("  FRAUD DETECTION API — ARCHITECTURE PERFORMANCE TESTER")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("═" * 62 + "\n")

    # Payloads
    payloads: List[dict] = []
    if cfg.get("dataset") and not cfg.get("use_reference"):
        if os.path.isfile(cfg["dataset"]):
            payloads = load_dataset_payloads(cfg["dataset"], max_samples=cfg["requests"]*2)
        else:
            print(f"  WARNING: Dataset not found: '{cfg['dataset']}' — falling back to synthetic payloads.\n")
    if not payloads:
        if cfg.get("use_reference"):
            payloads = [REFERENCE_PAYLOAD] * max(cfg["requests"]*2, 200)
            print("  Using fixed reference payload (Kaggle sample) for all requests.\n")
        else:
            payloads = [synthetic_payload() for _ in range(max(cfg["requests"]*2, 200))]
            print(f"  Using {len(payloads)} synthetic transaction payloads.\n")

    # Endpoint map
    endpoints: Dict[str, str] = {}
    if not cfg.get("skip_container"):
        endpoints["container"]  = cfg.get("container",  DEFAULT_ENDPOINTS["container"])
    if not cfg.get("skip_serverless"):
        endpoints["serverless"] = cfg.get("serverless", DEFAULT_ENDPOINTS["serverless"])
    if not endpoints:
        sys.exit("ERROR: No endpoints selected.")

    shared_session = make_session()
    os.makedirs(cfg["output_dir"], exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_raw:        List[RequestResult]                            = []
    seq_summaries:  List[EndpointSummary]                          = []
    conc_summaries: List[EndpointSummary]                          = []
    seq_raw:        Dict[str, List[RequestResult]]                 = {}
    conc_raw:       Dict[str, List[RequestResult]]                 = {}
    cold_raw:       Dict[str, Tuple[RequestResult, RequestResult]] = {}
    batch_raw:      Dict[str, List[RequestResult]]                 = {}

    for name, base_url in endpoints.items():
        print(f"\n{'─' * 62}")
        print(f"  TESTING: {name.upper()}")
        print(f"  URL    : {base_url}")
        print(f"{'─' * 62}")

        fetch_health(shared_session, name, base_url)
        fetch_model_info(shared_session, name, base_url)

        if cfg["warmup"] > 0:
            warm_up(shared_session, name, base_url, payloads,
                    n=cfg["warmup"], timeout=cfg["timeout"])

        cold_result = warm_result = None
        if not cfg.get("no_cold_start"):
            cold_result, warm_result = measure_cold_start(
                shared_session, name, base_url, payloads, timeout=cfg["timeout"])
            cold_raw[name] = (cold_result, warm_result)
            fetch_startup_info(shared_session, name, base_url)

        if cfg.get("cold_start_only"):
            continue

        print(f"\n  [Sequential] {cfg['requests']} requests → /predict")
        seq_results, seq_wall = run_sequential(
            shared_session, name, base_url, payloads, cfg["requests"], cfg["timeout"])
        seq_summary = summarise(seq_results, seq_wall, name,
                                base_url+"/predict", cold_result, warm_result, concurrency=1)
        print_summary(seq_summary, f"{name.upper()} — Sequential", concurrency=1)
        seq_summaries.append(seq_summary)
        seq_raw[name] = seq_results
        all_raw.extend(seq_results)

        print(f"\n  [Concurrent] {cfg['requests']} requests, {cfg['concurrency']} threads → /predict")
        conc_results, conc_wall = run_concurrent(
            shared_session, name, base_url, payloads,
            cfg["requests"], cfg["concurrency"], cfg["timeout"])
        conc_summary = summarise(conc_results, conc_wall, name,
                                 base_url+"/predict", cold_result, warm_result,
                                 concurrency=cfg["concurrency"])
        print_summary(conc_summary, f"{name.upper()} — Concurrent",
                      concurrency=cfg["concurrency"])
        conc_summaries.append(conc_summary)
        conc_raw[name] = conc_results
        all_raw.extend(conc_results)

        if cfg.get("run_batch"):
            print(f"\n  [Batch] {cfg['requests']} requests, batch_size={cfg['batch_size']} → /predict-batch")
            b_results, b_wall = run_batch_test(
                shared_session, name, base_url, payloads,
                cfg["requests"], cfg["batch_size"], cfg["timeout"])
            b_summary = summarise(b_results, b_wall, name,
                                  base_url+"/predict-batch", cold_result, warm_result)
            print_summary(b_summary, f"{name.upper()} — Batch (size={cfg['batch_size']})",
                          concurrency=1)
            batch_raw[name] = b_results
            all_raw.extend(b_results)

    if len(endpoints) > 1 and not cfg.get("cold_start_only"):
        print_comparison(seq_summaries, conc_summaries)

    if not cfg.get("cold_start_only"):
        print(f"\n{'─' * 62}")
        print("  EXPORTING RESULTS")
        raw_path     = os.path.join(cfg["output_dir"], f"results_raw_{ts}.csv")
        summary_path = os.path.join(cfg["output_dir"], f"results_summary_{ts}.csv")
        export_raw_csv(all_raw, raw_path)
        export_summary_csv(seq_summaries+conc_summaries, summary_path)
        if len(endpoints) > 1:
            html_path = os.path.join(cfg["output_dir"], f"comparison_{ts}.html")
            export_comparison_html(seq_summaries, conc_summaries, html_path)
        elif len(seq_summaries) == 1:
            html_path = os.path.join(cfg["output_dir"],
                                     f"report_{seq_summaries[0].name}_{ts}.html")
            export_single_html(seq_summaries[0], html_path, concurrency=cfg["concurrency"])
        print(f"{'─' * 62}\n")

    print("  Done. ✓\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Aborted.")
        sys.exit(0)
