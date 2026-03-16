"""
Fraud Detection API — Load Testing & Evaluation Script
=======================================================
Sends requests to both the containerized (Cloud Run) and serverless
(Cloud Functions) deployments and collects the metrics defined in the
project evaluation plan:

  1. Per-request latency (mean, p50, p95, p99)
  2. Cold-start vs. warm-start behaviour
  3. Throughput under load (requests/second)
  4. Operational notes (logged manually — see bottom of output)

Usage:
  # Test both endpoints
  python test_api.py \
    --container  https://YOUR_CLOUD_RUN_URL \
    --serverless https://YOUR_CLOUD_FUNCTION_URL \
    --requests   200 \
    --concurrency 10

  # Test one endpoint only
  python test_api.py --container https://YOUR_CLOUD_RUN_URL

  # Quick cold-start test only
  python test_api.py --container https://... --serverless https://... --cold-start-only
"""

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# ---------------------------------------------------------------------------
# Sample transaction (from Kaggle dataset — a known legitimate transaction)
# Used for all test requests so results are comparable across environments.
# ---------------------------------------------------------------------------

SAMPLE_TRANSACTION = {
    "Time": 406.0, "Amount": 29.99,
    "V1": -1.3598071, "V2": -0.0727811, "V3":  2.5363467, "V4":  1.3781552,
    "V5": -0.3383208, "V6":  0.4623878, "V7":  0.2395986, "V8":  0.0986979,
    "V9":  0.3637870, "V10": 0.0907941, "V11":-0.5515995, "V12":-0.6178009,
    "V13":-0.9913898, "V14":-0.3111694, "V15": 1.4681770, "V16":-0.4704005,
    "V17": 0.2079708, "V18": 0.0257905, "V19": 0.4039930, "V20": 0.2514121,
    "V21":-0.0183067, "V22": 0.2778375, "V23":-0.1104739, "V24": 0.0669281,
    "V25": 0.1285394, "V26":-0.1891148, "V27": 0.1335584, "V28":-0.0210530,
}

PREDICT_PATH = "/predict"
HEALTH_PATH  = "/health"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def send_request(url: str, payload: dict, timeout: int = 30) -> dict:
    """Send a single POST /predict request and return timing + result."""
    t0 = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        return {"success": True, "latency_ms": elapsed_ms, "data": resp.json()}
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {"success": False, "latency_ms": elapsed_ms, "error": str(e)}


def percentile(data: list, p: float) -> float:
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    f, c = int(k), int(k) + 1
    if c >= len(sorted_data):
        return sorted_data[-1]
    return sorted_data[f] + (sorted_data[c] - sorted_data[f]) * (k - f)


def print_stats(label: str, latencies: list, successes: int, total: int, elapsed_s: float):
    print(f"\n  {'─'*48}")
    print(f"  {label}")
    print(f"  {'─'*48}")
    print(f"  Requests   : {total}  |  Succeeded: {successes}  |  Failed: {total - successes}")
    print(f"  Throughput : {total / elapsed_s:.2f} req/s  (wall time: {elapsed_s:.2f}s)")
    if latencies:
        print(f"  Latency (ms):")
        print(f"    Mean : {statistics.mean(latencies):.1f}")
        print(f"    p50  : {percentile(latencies, 50):.1f}")
        print(f"    p95  : {percentile(latencies, 95):.1f}")
        print(f"    p99  : {percentile(latencies, 99):.1f}")
        print(f"    Min  : {min(latencies):.1f}")
        print(f"    Max  : {max(latencies):.1f}")


# ---------------------------------------------------------------------------
# Test 1: Cold-start measurement
# Sends a single request after a deliberate idle gap so the instance
# (for serverless) is likely to have been recycled.
# ---------------------------------------------------------------------------

def test_cold_start(base_url: str, label: str, idle_seconds: int = 0):
    """
    Measure the first-request latency (cold start).
    For meaningful cold-start data, wait `idle_seconds` before calling
    (Cloud Functions typically recycles after ~5-15 min of inactivity).
    The script logs this as-is; manual interpretation is needed.
    """
    print(f"\n  [Cold-start] {label}")
    if idle_seconds:
        print(f"  Waiting {idle_seconds}s to allow instance recycling...")
        time.sleep(idle_seconds)

    url    = base_url.rstrip("/") + PREDICT_PATH
    result = send_request(url, SAMPLE_TRANSACTION)

    status = "OK" if result["success"] else f"FAILED: {result.get('error')}"
    print(f"  First-request latency: {result['latency_ms']:.1f} ms  [{status}]")

    # Immediately send a second request to capture warm latency
    warm = send_request(url, SAMPLE_TRANSACTION)
    print(f"  Second-request (warm): {warm['latency_ms']:.1f} ms")

    return result["latency_ms"], warm["latency_ms"]


# ---------------------------------------------------------------------------
# Test 2: Sequential latency (baseline, no concurrency)
# ---------------------------------------------------------------------------

def test_sequential(base_url: str, label: str, n_requests: int):
    print(f"\n  [Sequential] {label}  ({n_requests} requests)")
    url       = base_url.rstrip("/") + PREDICT_PATH
    latencies = []
    successes = 0

    t_start = time.perf_counter()
    for i in range(n_requests):
        result = send_request(url, SAMPLE_TRANSACTION)
        if result["success"]:
            latencies.append(result["latency_ms"])
            successes += 1
        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{n_requests} done...")
    elapsed = time.perf_counter() - t_start

    print_stats(f"Sequential — {label}", latencies, successes, n_requests, elapsed)
    return latencies


# ---------------------------------------------------------------------------
# Test 3: Concurrent load test
# ---------------------------------------------------------------------------

def test_concurrent(base_url: str, label: str, n_requests: int, concurrency: int):
    print(f"\n  [Concurrent] {label}  "
          f"({n_requests} requests, {concurrency} concurrent workers)")
    url       = base_url.rstrip("/") + PREDICT_PATH
    latencies = []
    successes = 0

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(send_request, url, SAMPLE_TRANSACTION)
                   for _ in range(n_requests)]
        for fut in as_completed(futures):
            result = fut.result()
            if result["success"]:
                latencies.append(result["latency_ms"])
                successes += 1
    elapsed = time.perf_counter() - t_start

    print_stats(f"Concurrent ({concurrency} workers) — {label}",
                latencies, successes, n_requests, elapsed)
    return latencies


# ---------------------------------------------------------------------------
# Summary comparison table
# ---------------------------------------------------------------------------

def print_comparison(container_seq, serverless_seq, container_conc, serverless_conc):
    def m(lst): return f"{statistics.mean(lst):.1f}" if lst else "N/A"
    def p(lst, pct): return f"{percentile(lst, pct):.1f}" if lst else "N/A"

    print("\n\n" + "=" * 60)
    print("  COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Metric':<30} {'Container':>12} {'Serverless':>12}")
    print(f"  {'-'*54}")
    print(f"  {'Sequential mean latency (ms)':<30} {m(container_seq):>12} {m(serverless_seq):>12}")
    print(f"  {'Sequential p95 latency (ms)':<30} {p(container_seq,95):>12} {p(serverless_seq,95):>12}")
    print(f"  {'Concurrent mean latency (ms)':<30} {m(container_conc):>12} {m(serverless_conc):>12}")
    print(f"  {'Concurrent p95 latency (ms)':<30} {p(container_conc,95):>12} {p(serverless_conc,95):>12}")
    print("=" * 60)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Load test the fraud detection API on container and serverless."
    )
    parser.add_argument("--container",       type=str, default=None,
                        help="Cloud Run base URL (e.g. https://fraud-detect-xxxxx.run.app)")
    parser.add_argument("--serverless",      type=str, default=None,
                        help="Cloud Functions base URL")
    parser.add_argument("--requests",        type=int, default=100,
                        help="Number of requests per test (default: 100)")
    parser.add_argument("--concurrency",     type=int, default=10,
                        help="Number of concurrent workers (default: 10)")
    parser.add_argument("--cold-start-only", action="store_true",
                        help="Only run the cold-start test")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.container and not args.serverless:
        print("Error: provide at least one of --container or --serverless")
        return

    endpoints = []
    if args.container:
        endpoints.append((args.container, "Cloud Run (Container)"))
    if args.serverless:
        endpoints.append((args.serverless, "Cloud Functions (Serverless)"))

    print("=" * 60)
    print("  Fraud Detection API — Evaluation Script")
    print("=" * 60)
    print(f"  Endpoints under test:")
    for url, label in endpoints:
        print(f"    {label}: {url}")
    print(f"  Requests per test : {args.requests}")
    print(f"  Concurrency       : {args.concurrency}")

    results = {}

    # --- Cold-start test ---
    for url, label in endpoints:
        cold, warm = test_cold_start(url, label, idle_seconds=0)
        results.setdefault(label, {})["cold_ms"] = cold
        results[label]["warm_ms"] = warm

    if args.cold_start_only:
        return

    # --- Sequential test ---
    seq_results = {}
    for url, label in endpoints:
        latencies = test_sequential(url, label, args.requests)
        results[label]["seq_latencies"] = latencies
        seq_results[label] = latencies

    # --- Concurrent test ---
    conc_results = {}
    for url, label in endpoints:
        latencies = test_concurrent(url, label, args.requests, args.concurrency)
        results[label]["conc_latencies"] = latencies
        conc_results[label] = latencies

    # --- Summary ---
    if args.container and args.serverless:
        c_label = "Cloud Run (Container)"
        s_label = "Cloud Functions (Serverless)"
        print_comparison(
            seq_results.get(c_label, []),
            seq_results.get(s_label, []),
            conc_results.get(c_label, []),
            conc_results.get(s_label, []),
        )

    # Save raw results to JSON for further analysis
    output = {}
    for label, data in results.items():
        output[label] = {
            "cold_start_ms": data.get("cold_ms"),
            "warm_start_ms": data.get("warm_ms"),
            "sequential_latencies_ms": data.get("seq_latencies", []),
            "concurrent_latencies_ms": data.get("conc_latencies", []),
        }

    with open("test_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("  Raw results saved to: test_results.json")


if __name__ == "__main__":
    main()
