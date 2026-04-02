"""
=============================================================================
  Fraud Detection API - Architecture Performance Tester  
  Project : Credit Card Fraud Detection - Container vs Serverless Comparison
=============================================================================

Features
--------
  • Fixed reference payload (Kaggle sample) for perfectly comparable runs
  • Optional real-dataset payloads from creditcard.csv (pandas)
  • Warm-up phase to prime connections (results discarded)
  • Cold-start detection - first-request latency measured separately
  • Sequential baseline test
  • Concurrent / parallel load test
  • Per-endpoint stats: avg, median, p50, p95, p99, min, max
  • Throughput (req/s) measurement
  • ASCII latency histogram
  • Side-by-side comparison table with best-value markers (✓)
  • Exports: timestamped raw CSV + summary CSV + test_results.json
  • HTTP session with connection pooling + configurable retries
  • Interactive setup wizard OR plain CLI flags (--no-interactive)
  • tqdm progress bar when available; graceful degradation otherwise

Usage
-----
  # Interactive wizard (default)
  python fraud_api_tester_merged.py

  # CLI - both endpoints
  python fraud_api_tester_merged.py --no-interactive \
      --container  https://YOUR-CLOUD-RUN-URL \
      --serverless https://YOUR-CLOUD-FUNCTION-URL \
      --requests 200 --concurrency 10

  # CLI - container only, real dataset, skip cold-start
  python fraud_api_tester_merged.py --no-interactive \
      --container https://YOUR-CLOUD-RUN-URL \
      --skip-serverless \
      --dataset ./dataset/creditcard.csv \
      --no-cold-start

  # Quick cold-start check only
  python fraud_api_tester_merged.py --no-interactive \
      --container https://... --serverless https://... \
      --cold-start-only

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

# ── required ──────────────────────────────────────────────────────────────────
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    sys.exit("ERROR: Install 'requests'  →  pip install requests")

# ── optional ──────────────────────────────────────────────────────────────────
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


# ══════════════════════════════════════════════════════════════════════════════
#  Configuration
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_ENDPOINTS: Dict[str, str] = {
    "container":  "https://YOUR-CLOUD-RUN-URL/predict",
    "serverless": "https://YOUR-CLOUD-FUNCTION-URL/predict",
}

PREDICT_PATH = "/predict"
HEALTH_PATH  = "/health"

FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# ---------------------------------------------------------------------------
# Fixed reference payload - from Kaggle creditcard.csv (a known-legitimate
# transaction).  Used when no dataset is provided so results are directly
# comparable across environments and runs.
# ---------------------------------------------------------------------------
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


# ══════════════════════════════════════════════════════════════════════════════
#  Data structures
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class RequestResult:
    endpoint_name: str
    request_index: int
    latency_ms: float
    status_code: int
    success: bool
    is_cold_start: bool = False
    error: Optional[str] = None
    response_body: Optional[dict] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class EndpointSummary:
    name: str
    total_requests: int
    successful: int
    failed: int
    success_rate: float
    latencies: List[float]        # ms, successful non-cold-start requests
    avg_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_rps: float
    cold_start_ms: Optional[float]
    warm_start_ms: Optional[float]  # second request after cold start
    wall_time_s: float


# ══════════════════════════════════════════════════════════════════════════════
#  HTTP session factory
# ══════════════════════════════════════════════════════════════════════════════

def make_session(retries: int = 1, timeout: int = 30) -> requests.Session:
    """Return a requests.Session with retry logic and connection pooling."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=0.3,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["POST"],
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=20,
        pool_maxsize=50,
    )
    session.mount("https://", adapter)
    session.mount("http://",  adapter)
    session.headers.update({"Content-Type": "application/json"})
    return session


# ══════════════════════════════════════════════════════════════════════════════
#  Payload generation
# ══════════════════════════════════════════════════════════════════════════════

def synthetic_payload() -> dict:
    """Randomly generated transaction matching the API's expected schema."""
    return {
        "Time":   float(random.randint(0, 172800)),
        **{f"V{i}": round(random.gauss(0, 1), 6) for i in range(1, 29)},
        "Amount": round(random.expovariate(1 / 88) + 0.01, 2),
    }


def load_dataset_payloads(csv_path: str, max_samples: int = 1000) -> List[dict]:
    """Load real transaction rows from the creditcard CSV (drops Class column)."""
    if not HAS_PANDAS:
        print("WARNING: pandas not available - falling back to synthetic payloads.")
        return []
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["Class"], errors="ignore")
    df = df[FEATURE_NAMES]
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    payloads = df.to_dict(orient="records")
    print(f"  Loaded {len(payloads)} real samples from '{csv_path}'")
    return payloads


# ══════════════════════════════════════════════════════════════════════════════
#  Startup info (GCS fetch time breakdown)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_startup_info(session: requests.Session, name: str, base_url: str) -> dict:
    """
    Calls /startup-info on the deployed API to retrieve server-side artifact
    fetch time from GCS. Run immediately after cold-start measurement so the
    instance is still warm and startup data is fresh.

    Breaks cold-start into two components:
      GCS fetch time       = time spent downloading model from Cloud Storage
      Infrastructure init  = total cold-start latency - GCS fetch time
    """
    # Strip /predict from the end of the URL to get the base
    base = base_url.rstrip("/")
    if base.endswith("/predict"):
        base = base[: -len("/predict")]

    url = base + "/startup-info"
    try:
        resp = session.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        gcs_ms   = data.get("artifact_fetch_time_ms", "N/A")
        source   = data.get("model_source", "N/A")
        features = data.get("feature_count", "N/A")
        print(f"\n  [Startup Info] {name}")
        print(f"    Model source          : {source}")
        print(f"    GCS artifact fetch    : {gcs_ms} ms")
        print(f"    Feature count         : {features}")
        return data
    except Exception as e:
        print(f"\n  [Startup Info] {name} - could not retrieve: {e}")
        return {}


# ══════════════════════════════════════════════════════════════════════════════
#  Single request worker
# ══════════════════════════════════════════════════════════════════════════════

def send_request(
    session: requests.Session,
    endpoint_name: str,
    url: str,
    payload: dict,
    request_index: int,
    timeout: int = 30,
    is_cold_start: bool = False,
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
            is_cold_start=is_cold_start,
            response_body=body,
        )
    except requests.exceptions.Timeout:
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(
            endpoint_name=endpoint_name, request_index=request_index,
            latency_ms=latency_ms, status_code=0, success=False,
            is_cold_start=is_cold_start, error="Timeout",
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(
            endpoint_name=endpoint_name, request_index=request_index,
            latency_ms=latency_ms, status_code=0, success=False,
            is_cold_start=is_cold_start, error=str(exc),
        )


# ══════════════════════════════════════════════════════════════════════════════
#  Warm-up phase
# ══════════════════════════════════════════════════════════════════════════════

def warm_up(
    session: requests.Session,
    endpoint_name: str,
    url: str,
    payloads: List[dict],
    n: int = 3,
) -> None:
    print(f"  -> Warming up '{endpoint_name}' ({n} requests, results discarded)...")
    for i in range(n):
        send_request(session, endpoint_name, url, payloads[i % len(payloads)], -1, timeout=45)
    print(f"  -> Warm-up complete.")


# ══════════════════════════════════════════════════════════════════════════════
#  Cold-start measurement (standalone - mirrors test_api_combined approach)
# ══════════════════════════════════════════════════════════════════════════════

def measure_cold_start(
    session: requests.Session,
    endpoint_name: str,
    url: str,
    payloads: List[dict],
    idle_seconds: int = 0,
    timeout: int = 60,
) -> Tuple[RequestResult, RequestResult]:
    """
    Send two back-to-back requests: cold (first) and warm (second).
    If idle_seconds > 0, sleep first to allow serverless instance recycling.
    Returns (cold_result, warm_result).
    """
    if idle_seconds:
        print(f"  -> Waiting {idle_seconds}s to allow instance recycling...")
        time.sleep(idle_seconds)

    print(f"  -> Measuring cold start for '{endpoint_name}'...")
    cold = send_request(session, endpoint_name, url, payloads[0], 0,
                        timeout=timeout, is_cold_start=True)
    cold_label = (f"{cold.latency_ms:.1f} ms" if cold.success
                  else f"FAILED ({cold.error})")
    print(f"     Cold-start latency : {cold_label}")

    warm = send_request(session, endpoint_name, url, payloads[1 % len(payloads)], 1,
                        timeout=timeout, is_cold_start=False)
    print(f"     Warm follow-up     : {warm.latency_ms:.1f} ms")
    return cold, warm


# ══════════════════════════════════════════════════════════════════════════════
#  Load test (sequential then concurrent)
# ══════════════════════════════════════════════════════════════════════════════

def run_sequential(
    session: requests.Session,
    endpoint_name: str,
    url: str,
    payloads: List[dict],
    n_requests: int,
    timeout: int,
) -> Tuple[List[RequestResult], float]:
    """Send n_requests one at a time. Returns (results, wall_time_s)."""
    results: List[RequestResult] = []
    t_start = time.perf_counter()

    iterator = range(n_requests)
    if HAS_TQDM:
        iterator = tqdm(iterator, desc=f"  Sequential '{endpoint_name}'", unit="req")

    for i in iterator:
        payload = payloads[i % len(payloads)]
        results.append(send_request(session, endpoint_name, url, payload, i, timeout))
        if not HAS_TQDM and (i + 1) % 20 == 0:
            print(f"    {i+1}/{n_requests} done...")

    return results, time.perf_counter() - t_start


def run_concurrent(
    session: requests.Session,
    endpoint_name: str,
    url: str,
    payloads: List[dict],
    n_requests: int,
    concurrency: int,
    timeout: int,
) -> Tuple[List[RequestResult], float]:
    """Send n_requests with <concurrency> threads. Returns (results, wall_time_s)."""
    results: List[RequestResult] = []
    t_start = time.perf_counter()

    futures = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        iterator = range(n_requests)
        if HAS_TQDM:
            iterator = tqdm(iterator, desc=f"  Concurrent '{endpoint_name}'", unit="req")
        for i in iterator:
            payload = payloads[i % len(payloads)]
            futures.append(pool.submit(
                send_request, session, endpoint_name, url, payload, i, timeout, False,
            ))
        for future in as_completed(futures):
            results.append(future.result())

    return results, time.perf_counter() - t_start


# ══════════════════════════════════════════════════════════════════════════════
#  Statistics
# ══════════════════════════════════════════════════════════════════════════════

def pct(data: List[float], p: float) -> float:
    """p-th percentile with numpy if available, else linear interpolation."""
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


def summarise(
    results: List[RequestResult],
    wall_time_s: float,
    name: str,
    cold_result: Optional[RequestResult] = None,
    warm_result: Optional[RequestResult] = None,
) -> EndpointSummary:
    # Exclude cold-start from latency stats so they reflect steady-state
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

    return EndpointSummary(
        name=name,
        total_requests=len(results),
        successful=len(all_success),
        failed=len(results) - len(all_success),
        success_rate=len(all_success) / len(results) * 100 if results else 0.0,
        latencies=latencies,
        avg_ms=avg,
        median_ms=median,
        min_ms=mn,
        max_ms=mx,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        throughput_rps=throughput,
        cold_start_ms=cold_ms,
        warm_start_ms=warm_ms,
        wall_time_s=wall_time_s,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  ASCII Histogram
# ══════════════════════════════════════════════════════════════════════════════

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
        bar = "█" * int(count / max_count * width)
        lines.append(f"  {lo:7.1f}-{hi:7.1f} ms | {bar:<{width}} {count}")
    return "\n".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════════════════════
#  Report printing
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(summary: EndpointSummary, label: str = "") -> None:
    sep = "-" * 60
    tag = label or summary.name.upper()
    print(f"\n{'=' * 60}")
    print(f"  ENDPOINT: {tag}")
    print(f"{'=' * 60}")
    print(f"  Requests      : {summary.total_requests}")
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
    print(sep)
    print(f"  Throughput    : {summary.throughput_rps:>8.2f} req/s")
    print(f"  Wall time     : {summary.wall_time_s:>8.2f} s")
    print(f"\n  Latency Distribution:")
    print(ascii_histogram(summary.latencies))


def print_comparison(seq_summaries: List[EndpointSummary],
                     conc_summaries: List[EndpointSummary]) -> None:
    all_summaries = seq_summaries + conc_summaries
    if not all_summaries:
        return

    print(f"\n{'=' * 72}")
    print("  ARCHITECTURE COMPARISON")
    print(f"{'=' * 72}")

    def _best_marker(values, lower_is_better=True):
        best = min(values) if lower_is_better else max(values)
        return [" *" if abs(v - best) < 1e-9 else "  " for v in values]

    def _row(label, values, lower_is_better=True):
        markers = _best_marker(values, lower_is_better)
        cols = "".join(f"{v:>12.2f}{m}" for v, m in zip(values, markers))
        print(f"  {label:<32}{cols}")

    names = [s.name for s in seq_summaries]
    header = f"  {'Metric':<32}" + "".join(f"{n:>14}" for n in names)
    print(header)
    print("  " + "-" * (32 + 14 * len(names)))

    print("\n  -- Sequential --")
    _row("Avg latency (ms)",    [s.avg_ms  for s in seq_summaries])
    _row("p95 latency (ms)",    [s.p95_ms  for s in seq_summaries])
    _row("p99 latency (ms)",    [s.p99_ms  for s in seq_summaries])
    _row("Throughput (req/s)",  [s.throughput_rps for s in seq_summaries], False)

    if conc_summaries:
        print("\n  -- Concurrent --")
        _row("Avg latency (ms)",   [s.avg_ms  for s in conc_summaries])
        _row("p95 latency (ms)",   [s.p95_ms  for s in conc_summaries])
        _row("p99 latency (ms)",   [s.p99_ms  for s in conc_summaries])
        _row("Throughput (req/s)", [s.throughput_rps for s in conc_summaries], False)

    print("\n  -- Cold Start --")
    cold_vals = [s.cold_start_ms or 0 for s in seq_summaries]
    warm_vals = [s.warm_start_ms or 0 for s in seq_summaries]
    _row("Cold-start (ms)",   cold_vals)
    _row("Warm follow-up (ms)", warm_vals)

    print(f"\n  (* = better value)\n{'=' * 72}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  CSV + JSON export
# ══════════════════════════════════════════════════════════════════════════════

def export_raw_csv(results: List[RequestResult], path: str) -> None:
    fieldnames = ["endpoint_name", "request_index", "latency_ms",
                  "status_code", "success", "is_cold_start", "error", "timestamp"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "endpoint_name": r.endpoint_name,
                "request_index": r.request_index,
                "latency_ms":    round(r.latency_ms, 4),
                "status_code":   r.status_code,
                "success":       r.success,
                "is_cold_start": r.is_cold_start,
                "error":         r.error or "",
                "timestamp":     round(r.timestamp, 4),
            })
    print(f"  Raw CSV    -> {path}")


def export_summary_csv(summaries: List[EndpointSummary], path: str) -> None:
    fieldnames = ["endpoint", "total_requests", "successful", "failed",
                  "success_rate_pct", "avg_ms", "median_ms", "p50_ms", "p95_ms",
                  "p99_ms", "min_ms", "max_ms", "throughput_rps",
                  "cold_start_ms", "warm_start_ms", "wall_time_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow({
                "endpoint":         s.name,
                "total_requests":   s.total_requests,
                "successful":       s.successful,
                "failed":           s.failed,
                "success_rate_pct": round(s.success_rate, 2),
                "avg_ms":           round(s.avg_ms, 4),
                "median_ms":        round(s.median_ms, 4),
                "p50_ms":           round(s.p50_ms, 4),
                "p95_ms":           round(s.p95_ms, 4),
                "p99_ms":           round(s.p99_ms, 4),
                "min_ms":           round(s.min_ms, 4),
                "max_ms":           round(s.max_ms, 4),
                "throughput_rps":   round(s.throughput_rps, 4),
                "cold_start_ms":    round(s.cold_start_ms, 4) if s.cold_start_ms else "",
                "warm_start_ms":    round(s.warm_start_ms, 4) if s.warm_start_ms else "",
                "wall_time_s":      round(s.wall_time_s, 4),
            })
    print(f"  Summary CSV-> {path}")


def export_json(
    seq_results: Dict[str, List[RequestResult]],
    conc_results: Dict[str, List[RequestResult]],
    cold_results: Dict[str, Tuple[RequestResult, RequestResult]],
    path: str,
) -> None:
    output = {}
    for name in set(list(seq_results) + list(conc_results)):
        output[name] = {
            "cold_start_ms":           cold_results[name][0].latency_ms if name in cold_results else None,
            "warm_start_ms":           cold_results[name][1].latency_ms if name in cold_results else None,
            "sequential_latencies_ms": [r.latency_ms for r in seq_results.get(name, []) if r.success],
            "concurrent_latencies_ms": [r.latency_ms for r in conc_results.get(name, []) if r.success],
        }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  JSON       -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Interactive wizard
# ══════════════════════════════════════════════════════════════════════════════

def _prompt(question: str, default: str = "") -> str:
    default_hint = f"  [default: {default}]" if default else ""
    try:
        raw = input(f"  {question}{default_hint}\n  > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\n  Aborted.")
        sys.exit(0)
    if raw.lower() in ("q", "quit", "exit"):
        print("\n  Aborted.")
        sys.exit(0)
    return raw if raw else default


def _prompt_int(question: str, default: int, min_val: int = 0) -> int:
    while True:
        raw = _prompt(question, str(default))
        try:
            val = int(raw)
            if val < min_val:
                print(f"  x  Must be >= {min_val}.")
                continue
            return val
        except ValueError:
            print("  x  Please enter a whole number.")


def _prompt_yn(question: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    raw = _prompt(f"{question} ({hint})", "y" if default else "n").lower()
    return raw in ("y", "yes")


def _divider(char: str = "-", width: int = 60) -> None:
    print("  " + char * width)


def interactive_wizard() -> dict:
    print("\n  " + "=" * 60)
    print("   FRAUD DETECTION API - PERFORMANCE TESTER")
    print("   Interactive Setup Wizard")
    print("  " + "=" * 60)
    print("  Press Enter to accept the [default]. Type q to quit.\n")

    config: dict = {}

    # Endpoints
    _divider()
    print("  [1/7]  ENDPOINTS TO TEST\n")
    print("    1 - Both  (container + serverless)")
    print("    2 - Container only  (Cloud Run)")
    print("    3 - Serverless only  (Cloud Functions)")
    while True:
        choice = _prompt("Choose an option", "1")
        if choice in ("1", "2", "3"):
            break
        print("  x  Enter 1, 2, or 3.")
    config["skip_container"]  = (choice == "3")
    config["skip_serverless"] = (choice == "2")

    _divider()
    print("  [2/7]  ENDPOINT URLs\n")
    if not config["skip_container"]:
        config["container"]  = _prompt("Container URL  (Cloud Run /predict)",  DEFAULT_ENDPOINTS["container"])
    if not config["skip_serverless"]:
        config["serverless"] = _prompt("Serverless URL  (Cloud Functions /predict)", DEFAULT_ENDPOINTS["serverless"])

    _divider()
    print("  [3/7]  LOAD PARAMETERS\n")
    config["requests"]    = _prompt_int("Total requests per endpoint", 100, min_val=1)
    config["concurrency"] = _prompt_int("Concurrent threads", 5, min_val=1)

    _divider()
    print("  [4/7]  WARM-UP\n")
    print("  Warm-up primes connections before measurement (results discarded).\n")
    config["warmup"] = _prompt_int("Warm-up requests (0 to disable)", 3, min_val=0)

    _divider()
    print("  [5/7]  COLD-START DETECTION\n")
    print("  Measures first-request latency. Second request captures warm latency.\n")
    config["no_cold_start"] = not _prompt_yn("Enable cold-start measurement?", default=True)

    _divider()
    print("  [6/7]  PAYLOAD SOURCE\n")
    print("    1 - Real dataset       (rows from creditcard.csv)  [default]")
    print("    2 - Reference payload  (fixed Kaggle sample - most comparable)")
    print("    3 - Synthetic payloads (random per-request)")
    while True:
        ds_choice = _prompt("Choose an option", "1")
        if ds_choice in ("1", "2", "3"):
            break
        print("  x  Enter 1, 2, or 3.")

    config["use_reference"] = (ds_choice == "2")
    config["dataset"] = None
    if ds_choice == "1":
        path = _prompt("Path to dataset CSV", "./Dataset/creditcard.csv")
        if os.path.isfile(path):
            config["dataset"] = path
        else:
            print(f"  WARNING: File not found: '{path}' - falling back to reference payload.")

    _divider()
    print("  [7/7]  OUTPUT\n")
    config["output_dir"] = _prompt("Directory for output files", "./output")
    config["timeout"]    = _prompt_int("Per-request timeout (seconds)", 30, min_val=1)
    config["cold_start_only"] = _prompt_yn("Run cold-start test only?", default=False)

    _divider("=")
    print("  CONFIGURATION SUMMARY\n")
    if not config["skip_container"]:
        print(f"  Container URL   : {config.get('container', '-')}")
    if not config["skip_serverless"]:
        print(f"  Serverless URL  : {config.get('serverless', '-')}")
    print(f"  Requests        : {config['requests']} per endpoint")
    print(f"  Concurrency     : {config['concurrency']} threads")
    print(f"  Warm-up         : {config['warmup']} requests")
    print(f"  Cold-start      : {'yes' if not config['no_cold_start'] else 'no'}")
    payload_label = (config["dataset"] if config.get("dataset")
                     else "reference" if config.get("use_reference")
                     else "synthetic")
    print(f"  Payload source  : {payload_label}")
    print(f"  Output dir      : {config['output_dir']}")
    print(f"  Timeout         : {config['timeout']}s")
    _divider("=")

    if not _prompt_yn("\n  Start the test with these settings?", default=True):
        print("\n  Cancelled.\n")
        sys.exit(0)

    return config


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fraud Detection API - Performance Tester",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--no-interactive",  action="store_true",
                        help="Skip the wizard and use CLI flags directly")
    parser.add_argument("--container",   default=DEFAULT_ENDPOINTS["container"])
    parser.add_argument("--serverless",  default=DEFAULT_ENDPOINTS["serverless"])
    parser.add_argument("--requests",  "-n", type=int, default=100)
    parser.add_argument("--concurrency", "-c", type=int, default=5)
    parser.add_argument("--warmup",      type=int, default=3)
    parser.add_argument("--timeout",     type=int, default=30)
    parser.add_argument("--dataset",     default="./Dataset/creditcard.csv",
                        help="Path to creditcard.csv for real payloads (default: ./Dataset/creditcard.csv)")
    parser.add_argument("--use-reference", action="store_true",
                        help="Force fixed Kaggle reference payload instead of dataset")
    parser.add_argument("--no-cold-start", action="store_true")
    parser.add_argument("--cold-start-only", action="store_true")
    parser.add_argument("--output-dir",  default="./output")
    parser.add_argument("--skip-container",  action="store_true")
    parser.add_argument("--skip-serverless", action="store_true")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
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
            "output_dir":      cli.output_dir,
            "skip_container":  cli.skip_container,
            "skip_serverless": cli.skip_serverless,
        }
    else:
        cfg = interactive_wizard()

    # Banner
    print("\n" + "=" * 62)
    print("  FRAUD DETECTION API - ARCHITECTURE PERFORMANCE TESTER")
    print(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 62 + "\n")

    # Payloads
    payloads: List[dict] = []
    if cfg.get("dataset") and not cfg.get("use_reference"):
        if os.path.isfile(cfg["dataset"]):
            payloads = load_dataset_payloads(cfg["dataset"],
                                             max_samples=cfg["requests"] * 2)
        else:
            print(f"  WARNING: Dataset file not found: '{cfg['dataset']}' - falling back to reference payload.\n")
    if not payloads:
        if cfg.get("use_reference") or not cfg.get("dataset"):
            payloads = [REFERENCE_PAYLOAD] * max(cfg["requests"] * 2, 200)
            print("  Using fixed reference payload (Kaggle sample) for all requests.\n")
        else:
            payloads = [synthetic_payload() for _ in range(max(cfg["requests"] * 2, 200))]
            print(f"  Using {len(payloads)} synthetic transaction payloads.\n")

    # Endpoint map
    endpoints: Dict[str, str] = {}
    if not cfg.get("skip_container"):
        endpoints["container"] = cfg.get("container", DEFAULT_ENDPOINTS["container"])
    if not cfg.get("skip_serverless"):
        endpoints["serverless"] = cfg.get("serverless", DEFAULT_ENDPOINTS["serverless"])

    if not endpoints:
        sys.exit("ERROR: No endpoints selected.")

    shared_session = make_session()
    os.makedirs(cfg["output_dir"], exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_raw_results: List[RequestResult] = []
    seq_summaries: List[EndpointSummary] = []
    conc_summaries: List[EndpointSummary] = []
    seq_raw: Dict[str, List[RequestResult]] = {}
    conc_raw: Dict[str, List[RequestResult]] = {}
    cold_raw: Dict[str, Tuple[RequestResult, RequestResult]] = {}

    for name, url in endpoints.items():
        print(f"\n{'=' * 62}")
        print(f"  TESTING : {name.upper()}")
        print(f"  URL     : {url}")
        print(f"{'=' * 62}")

        # Warm-up
        if cfg["warmup"] > 0:
            warm_up(shared_session, name, url, payloads, n=cfg["warmup"])

        # Cold-start
        cold_result = warm_result = None
        if not cfg.get("no_cold_start"):
            cold_result, warm_result = measure_cold_start(
                shared_session, name, url, payloads, timeout=cfg["timeout"]
            )
            cold_raw[name] = (cold_result, warm_result)
            # Fetch GCS artifact timing from the API immediately after cold start
            # so we can break down: total cold-start = GCS fetch + infrastructure init
            fetch_startup_info(shared_session, name, url)

        if cfg.get("cold_start_only"):
            continue

        # Sequential
        print(f"\n  [Sequential] {cfg['requests']} requests...")
        seq_results, seq_wall = run_sequential(
            shared_session, name, url, payloads,
            cfg["requests"], cfg["timeout"],
        )
        seq_summary = summarise(seq_results, seq_wall, name, cold_result, warm_result)
        print_summary(seq_summary, f"{name.upper()} - Sequential")
        seq_summaries.append(seq_summary)
        seq_raw[name] = seq_results
        all_raw_results.extend(seq_results)

        # Concurrent
        print(f"\n  [Concurrent] {cfg['requests']} requests, {cfg['concurrency']} threads...")
        conc_results, conc_wall = run_concurrent(
            shared_session, name, url, payloads,
            cfg["requests"], cfg["concurrency"], cfg["timeout"],
        )
        conc_summary = summarise(conc_results, conc_wall, name, cold_result, warm_result)
        print_summary(conc_summary, f"{name.upper()} - Concurrent")
        conc_summaries.append(conc_summary)
        conc_raw[name] = conc_results
        all_raw_results.extend(conc_results)

    # Comparison
    if len(endpoints) > 1 and not cfg.get("cold_start_only"):
        print_comparison(seq_summaries, conc_summaries)

    # Export
    if not cfg.get("cold_start_only"):
        print(f"\n{'=' * 62}")
        print("  EXPORTING RESULTS")
        raw_path     = os.path.join(cfg["output_dir"], f"results_raw_{ts}.csv")
        summary_path = os.path.join(cfg["output_dir"], f"results_summary_{ts}.csv")
        json_path    = os.path.join(cfg["output_dir"], f"test_results_{ts}.json")

        export_raw_csv(all_raw_results, raw_path)
        export_summary_csv(seq_summaries + conc_summaries, summary_path)
        export_json(seq_raw, conc_raw, cold_raw, json_path)
        print(f"{'=' * 62}\n")

    print("  Done.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Aborted.")
        sys.exit(0)