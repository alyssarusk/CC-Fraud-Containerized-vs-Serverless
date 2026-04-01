#!/usr/bin/env python3
"""
=============================================================================
  Fraud Detection API — Architecture Performance Tester
  Project : Credit Card Fraud Detection — Container vs Serverless Comparison
=============================================================================

Features
--------
  • Warm-up phase to prime connections
  • Cold-start detection (first-request latency spike)
  • Concurrent / parallel load testing
  • Per-endpoint statistics (avg, median, p95, p99, min, max)
  • Throughput (req/s) measurement
  • Success / error rate tracking
  • Latency histogram (ASCII, printed to console)
  • CSV export of raw results + summary
  • Optional: reads real samples from the credit card fraud CSV dataset

Usage
-----
  # Basic (synthetic payloads)
  python fraud_api_tester.py

  # With real dataset samples
  python fraud_api_tester.py --dataset ./dataset/creditcard.csv

  # Custom endpoints + load
  python fraud_api_tester.py \
      --container  https://your-cloud-run-url/predict \
      --serverless https://your-cloud-function-url/predict \
      --requests   200 \
      --concurrency 10 \
      --dataset    ./dataset/creditcard.csv

Dependencies
------------
  pip install requests pandas numpy tqdm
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

# ── optional deps (gracefully degrade) ────────────────────────────────────────
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    sys.exit("ERROR: Install 'requests'  →  pip install requests")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("WARNING: numpy not found — percentile stats will be approximated.\n")

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("WARNING: pandas not found — dataset loading disabled.\n")

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ══════════════════════════════════════════════════════════════════════════════
#  Configuration
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_ENDPOINTS: Dict[str, str] = {
    "container":  "https://YOUR-CLOUD-RUN-URL",
    "serverless": "https://YOUR-CLOUD-FUNCTION-URL",
}

# Feature names that match the dataset columns (excluding 'Class')
PREDICT_PATH = "/predict"
HEALTH_PATH  = "/health"

FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


# ══════════════════════════════════════════════════════════════════════════════
#  Data structures
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class RequestResult:
    endpoint_name: str
    request_index: int
    latency_ms: float          # round-trip latency in milliseconds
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
    latencies: List[float]      # ms, successful requests only
    avg_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float
    p99_ms: float
    throughput_rps: float       # requests per second (wall-clock)
    cold_start_ms: Optional[float]
    wall_time_s: float


# ══════════════════════════════════════════════════════════════════════════════
#  HTTP session factory (with retries + connection pooling)
# ══════════════════════════════════════════════════════════════════════════════

def make_session(retries: int = 1, timeout: int = 30) -> requests.Session:
    """Return a requests.Session with retry + keep-alive configured."""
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
    """Generate a realistic-looking synthetic transaction payload."""
    return {
        "Time":   float(random.randint(0, 172800)),
        **{f"V{i}": round(random.gauss(0, 1), 6) for i in range(1, 29)},
        "Amount": round(random.expovariate(1 / 88) + 0.01, 2),
    }


def load_dataset_payloads(csv_path: str, max_samples: int = 1000) -> List[dict]:
    """Load real transaction rows from the creditcard CSV."""
    if not HAS_PANDAS:
        print("WARNING: pandas not available — falling back to synthetic payloads.")
        return []

    df = pd.read_csv(csv_path)
    df = df.drop(columns=["Class"], errors="ignore")  # remove label
    df = df[FEATURE_NAMES]                             # keep feature order

    # Sample up to max_samples rows
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    payloads = df.to_dict(orient="records")
    print(f"Loaded {len(payloads)} real samples from '{csv_path}'")
    return payloads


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
    """Send one POST request and return a RequestResult."""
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
            endpoint_name=endpoint_name,
            request_index=request_index,
            latency_ms=latency_ms,
            status_code=0,
            success=False,
            is_cold_start=is_cold_start,
            error="Timeout",
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(
            endpoint_name=endpoint_name,
            request_index=request_index,
            latency_ms=latency_ms,
            status_code=0,
            success=False,
            is_cold_start=is_cold_start,
            error=str(exc),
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
    """Fire n warm-up requests (results discarded) to prime the connection."""
    print(f"  → Warming up '{endpoint_name}' ({n} requests, results discarded)…")
    for i in range(n):
        payload = payloads[i % len(payloads)]
        send_request(session, endpoint_name, url, payload, -1, timeout=45)
    print(f"  → Warm-up complete for '{endpoint_name}'")


# ══════════════════════════════════════════════════════════════════════════════
#  Load test (concurrent requests)
# ══════════════════════════════════════════════════════════════════════════════

def load_test(
    endpoint_name: str,
    url: str,
    payloads: List[dict],
    n_requests: int,
    concurrency: int,
    timeout: int,
    do_cold_start: bool = True,
) -> Tuple[List[RequestResult], float]:
    """
    Run n_requests against url with <concurrency> threads.
    Returns (results, wall_clock_seconds).
    """
    session = make_session()
    results: List[RequestResult] = []

    # ── Cold-start measurement (single request BEFORE thread pool) ────────────
    if do_cold_start:
        print(f"  → Measuring cold start for '{endpoint_name}'…")
        cs_result = send_request(
            session, endpoint_name, url,
            payloads[0], request_index=0,
            timeout=60, is_cold_start=True,
        )
        results.append(cs_result)
        cs_label = (
            f"{cs_result.latency_ms:.1f} ms"
            if cs_result.success
            else f"FAILED ({cs_result.error})"
        )
        print(f"     Cold-start latency: {cs_label}")

    # ── Concurrent load test ──────────────────────────────────────────────────
    remaining = n_requests - (1 if do_cold_start else 0)
    futures = []
    wall_start = time.perf_counter()

    iterator = range(1, remaining + 1)
    if HAS_TQDM:
        iterator = tqdm(iterator, desc=f"  Testing '{endpoint_name}'", unit="req")

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for i in iterator:
            payload = payloads[i % len(payloads)]
            futures.append(
                pool.submit(
                    send_request,
                    session, endpoint_name, url, payload,
                    i, timeout, False,
                )
            )
        for future in as_completed(futures):
            results.append(future.result())

    wall_time = time.perf_counter() - wall_start
    return results, wall_time


# ══════════════════════════════════════════════════════════════════════════════
#  Statistics
# ══════════════════════════════════════════════════════════════════════════════

def percentile(data: List[float], p: float) -> float:
    """Return the p-th percentile of data (0–100)."""
    if HAS_NUMPY:
        return float(np.percentile(data, p))
    # fallback: linear interpolation
    if not data:
        return 0.0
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
) -> EndpointSummary:
    successful = [r for r in results if r.success]
    failed     = [r for r in results if not r.success]
    latencies  = [r.latency_ms for r in successful]

    cold_start_latency = next(
        (r.latency_ms for r in results if r.is_cold_start and r.success), None
    )

    if latencies:
        avg    = statistics.mean(latencies)
        median = statistics.median(latencies)
        mn     = min(latencies)
        mx     = max(latencies)
        p95    = percentile(latencies, 95)
        p99    = percentile(latencies, 99)
    else:
        avg = median = mn = mx = p95 = p99 = 0.0

    throughput = len(results) / wall_time_s if wall_time_s > 0 else 0.0

    return EndpointSummary(
        name=name,
        total_requests=len(results),
        successful=len(successful),
        failed=len(failed),
        success_rate=len(successful) / len(results) * 100 if results else 0.0,
        latencies=latencies,
        avg_ms=avg,
        median_ms=median,
        min_ms=mn,
        max_ms=mx,
        p95_ms=p95,
        p99_ms=p99,
        throughput_rps=throughput,
        cold_start_ms=cold_start_latency,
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
        lo = mn + i * bin_width
        hi = lo + bin_width
        bar = "█" * int(count / max_count * width)
        lines.append(f"  {lo:7.1f}–{hi:7.1f} ms │ {bar:<{width}} {count}")
    return "\n".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════════════════════
#  Report printing
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(summary: EndpointSummary) -> None:
    sep = "─" * 60
    print(f"\n{'═' * 60}")
    print(f"  ENDPOINT: {summary.name.upper()}")
    print(f"{'═' * 60}")
    print(f"  Requests      : {summary.total_requests}")
    print(f"  Successful    : {summary.successful}  ({summary.success_rate:.1f}%)")
    print(f"  Failed        : {summary.failed}")
    print(f"{sep}")
    print(f"  Avg latency   : {summary.avg_ms:>8.2f} ms")
    print(f"  Median        : {summary.median_ms:>8.2f} ms")
    print(f"  Min           : {summary.min_ms:>8.2f} ms")
    print(f"  Max           : {summary.max_ms:>8.2f} ms")
    print(f"  p95           : {summary.p95_ms:>8.2f} ms")
    print(f"  p99           : {summary.p99_ms:>8.2f} ms")
    print(f"{sep}")
    if summary.cold_start_ms is not None:
        print(f"  Cold start    : {summary.cold_start_ms:>8.2f} ms")
    print(f"  Throughput    : {summary.throughput_rps:>8.2f} req/s")
    print(f"  Wall time     : {summary.wall_time_s:>8.2f} s")
    print(f"\n  Latency Distribution:")
    print(ascii_histogram(summary.latencies))


def _export_comparison_html(summaries: List[EndpointSummary], path: str, concurrency: int = 1) -> None:
    """Write a styled HTML comparison table to disk."""

    METRICS = [
        ("Total requests",      lambda s: s.total_requests,       False),
        ("Concurrency",         lambda s: concurrency,            False),
        ("Successful",          lambda s: s.successful,           False),
        ("Failed",              lambda s: s.failed,               True),
        ("Success rate (%)",    lambda s: s.success_rate,         False),
        ("Avg latency (ms)",    lambda s: s.avg_ms,               True),
        ("Median latency (ms)", lambda s: s.median_ms,            True),
        ("p95 latency (ms)",    lambda s: s.p95_ms,               True),
        ("p99 latency (ms)",    lambda s: s.p99_ms,               True),
        ("Min latency (ms)",    lambda s: s.min_ms,               True),
        ("Max latency (ms)",    lambda s: s.max_ms,               True),
        ("Throughput (req/s)",  lambda s: s.throughput_rps,       False),
        ("Wall time (s)",       lambda s: s.wall_time_s,          True),
        ("Cold start (ms)",     lambda s: s.cold_start_ms or 0,   True),
    ]

    names = [s.name for s in summaries]
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Build table rows
    rows_html = ""
    for i, (label, fn, lower_is_better) in enumerate(METRICS):
        values = [fn(s) for s in summaries]
        # Concurrency is identical across endpoints — no best-value marking
        mark_best = label != "Concurrency" and len(set(round(v, 6) for v in values)) > 1
        best   = (min(values) if lower_is_better else max(values)) if mark_best else None
        row_bg = "#1e1e2e" if i % 2 == 0 else "#181825"
        cells  = ""
        for v in values:
            is_best = mark_best and best is not None and abs(v - best) < 1e-9
            cell_style = "color:#a6e3a1;font-weight:700;" if is_best else "color:#cdd6f4;"
            tick = " ✓" if is_best else ""
            cells += f'<td style="text-align:right;padding:10px 18px;{cell_style}">{v:,.2f}{tick}</td>'
        rows_html += (
            f'<tr style="background:{row_bg};">'
            f'<td style="padding:10px 18px;color:#89b4fa;font-weight:500;">{label}</td>'
            f'{cells}</tr>\n'
        )

    # Build header cells
    header_cells = "".join(
        f'<th style="padding:12px 18px;background:#313244;color:#cba6f7;font-weight:700;'
        f'text-transform:uppercase;letter-spacing:.05em;">{n}</th>'
        for n in names
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fraud Detection API — Comparison Report</title>
<style>
  body {{ margin: 0; padding: 32px; background: #11111b; font-family: "Segoe UI", system-ui, sans-serif; color: #cdd6f4; }}
  h1   {{ font-size: 1.4rem; color: #cba6f7; margin-bottom: 4px; }}
  p    {{ margin: 0 0 24px; font-size: .85rem; color: #6c7086; }}
  table {{ border-collapse: collapse; width: 100%; min-width: 540px; border-radius: 10px; overflow: hidden; box-shadow: 0 4px 24px #0006; }}
  th   {{ text-align: right; }}
  th:first-child {{ text-align: left; }}
  tr:hover {{ filter: brightness(1.08); }}
  .legend {{ margin-top: 16px; font-size: .8rem; color: #a6e3a1; }}
</style>
</head>
<body>
<h1>Fraud Detection API — Architecture Comparison</h1>
<p>Generated: {ts}</p>
<table>
  <thead>
    <tr style="background:#181825;">
      <th style="padding:12px 18px;background:#313244;color:#cba6f7;font-weight:700;text-align:left;text-transform:uppercase;letter-spacing:.05em;">Metric</th>
      {header_cells}
    </tr>
  </thead>
  <tbody>
    {rows_html}
  </tbody>
</table>
<p class="legend">✓ = better value</p>
</body>
</html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Comparison HTML -> {path}")


def print_comparison(summaries: List[EndpointSummary],
                     html_path: Optional[str] = None,
                     concurrency: int = 1) -> None:
    if len(summaries) < 2:
        return

    print(f"\n{'=' * 72}")
    print("  ARCHITECTURE COMPARISON")
    print(f"{'=' * 72}")

    def _best_marker(values, lower_is_better=True):
        best = min(values) if lower_is_better else max(values)
        return [" ✓" if abs(v - best) < 1e-9 else "  " for v in values]

    def _row(label, values, lower_is_better=True):
        markers = _best_marker(values, lower_is_better)
        cols = "".join(f"{v:>12.2f}{m}" for v, m in zip(values, markers))
        print(f"  {label:<32}{cols}")

    names  = [s.name for s in summaries]
    header = f"  {'Metric':<32}" + "".join(f"{n:>14}" for n in names)
    print(header)
    print("  " + "-" * (32 + 14 * len(summaries)))

    _row("Total requests",       [s.total_requests       for s in summaries], False)
    _row("Successful",           [s.successful           for s in summaries], False)
    _row("Failed",               [s.failed               for s in summaries])
    _row("Success rate (%)",     [s.success_rate         for s in summaries], False)
    _row("Avg latency (ms)",     [s.avg_ms               for s in summaries])
    _row("Median latency (ms)",  [s.median_ms            for s in summaries])
    _row("p95 latency (ms)",     [s.p95_ms               for s in summaries])
    _row("p99 latency (ms)",     [s.p99_ms               for s in summaries])
    _row("Min latency (ms)",     [s.min_ms               for s in summaries])
    _row("Max latency (ms)",     [s.max_ms               for s in summaries])
    _row("Throughput (req/s)",   [s.throughput_rps       for s in summaries], False)
    _row("Wall time (s)",        [s.wall_time_s          for s in summaries])
    _row("Cold start (ms)",      [s.cold_start_ms or 0   for s in summaries])

    print(f"\n  (✓ = better value)\n{'=' * 72}\n")

    if html_path:
        _export_comparison_html(summaries, html_path, concurrency=concurrency)


# ══════════════════════════════════════════════════════════════════════════════
#  CSV export
# ══════════════════════════════════════════════════════════════════════════════

def export_raw_csv(results: List[RequestResult], path: str) -> None:
    fieldnames = [
        "endpoint_name", "request_index", "latency_ms",
        "status_code", "success", "is_cold_start", "error", "timestamp",
    ]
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
    print(f"  Raw results → {path}")


def export_summary_csv(summaries: List[EndpointSummary], path: str) -> None:
    fieldnames = [
        "endpoint", "total_requests", "successful", "failed",
        "success_rate_pct", "avg_ms", "median_ms", "min_ms", "max_ms",
        "p95_ms", "p99_ms", "throughput_rps", "cold_start_ms", "wall_time_s",
    ]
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
                "min_ms":           round(s.min_ms, 4),
                "max_ms":           round(s.max_ms, 4),
                "p95_ms":           round(s.p95_ms, 4),
                "p99_ms":           round(s.p99_ms, 4),
                "throughput_rps":   round(s.throughput_rps, 4),
                "cold_start_ms":    round(s.cold_start_ms, 4) if s.cold_start_ms else "",
                "wall_time_s":      round(s.wall_time_s, 4),
            })
    print(f"  Summary     → {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Interactive wizard helpers
# ══════════════════════════════════════════════════════════════════════════════

def _prompt(question: str, default: str = "") -> str:
    """
    Print a styled prompt and return stripped input (or default on blank).
    Type 'q' or 'quit' at any prompt to exit.
    """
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


def _prompt_int(question: str, default: int, min_val: int = 1) -> int:
    """Prompt for an integer with validation."""
    while True:
        raw = _prompt(question, str(default))
        try:
            val = int(raw)
            if val < min_val:
                print(f"  ✗  Must be ≥ {min_val}. Try again.")
                continue
            return val
        except ValueError:
            print("  ✗  Please enter a whole number.")


def _prompt_yn(question: str, default: bool = False) -> bool:
    """Prompt for a yes/no answer."""
    hint = "Y/n" if default else "y/N"
    raw = _prompt(f"{question} ({hint})", "y" if default else "n").lower()
    return raw in ("y", "yes")


def _divider(char: str = "─", width: int = 60) -> None:
    print("  " + char * width)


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

    # ── Which endpoints to test ────────────────────────────────────────────────
    _divider()
    print("  [1/7]  ENDPOINTS TO TEST\n")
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

    # ── Endpoint URLs ──────────────────────────────────────────────────────────
    _divider()
    print("  [2/7]  ENDPOINT URLs\n")

    if not config["skip_container"]:
        config["container"] = _prompt(
            "Container URL  (Cloud Run /predict)",
            DEFAULT_ENDPOINTS["container"],
        )

    if not config["skip_serverless"]:
        config["serverless"] = _prompt(
            "Serverless URL  (Cloud Functions /predict)",
            DEFAULT_ENDPOINTS["serverless"],
        )

    # ── Load parameters ────────────────────────────────────────────────────────
    _divider()
    print("  [3/7]  PREDICT PATH\n")
    print(f"  The tester will POST to  <base URL> + <predict path>.")
    print(f"  Default predict path: {PREDICT_PATH}\n")
    use_default_path = _prompt_yn("Use the default predict path?", default=True)
    if use_default_path:
        config["predict_path"] = PREDICT_PATH
        print(f"  -> Using default path: {PREDICT_PATH}")
    else:
        config["predict_path"] = _prompt(
            "Enter custom predict path (e.g. /api/v1/predict)",
            PREDICT_PATH,
        )
        if not config["predict_path"].startswith("/"):
            config["predict_path"] = "/" + config["predict_path"]
        print(f"  -> Using custom path: {config['predict_path']}")

    _divider()
    print("  [4/7]  LOAD PARAMETERS\n")
    config["requests"]    = _prompt_int("Total requests per endpoint", 100)
    config["concurrency"] = _prompt_int("Concurrent threads", 10)

    # ── Warm-up ────────────────────────────────────────────────────────────────
    _divider()
    print("  [4/7]  WARM-UP\n")
    print("  Warm-up sends a few requests before measurement to prime")
    print("  connections and JIT caches (results are discarded).\n")
    config["warmup"] = _prompt_int("Warm-up requests (0 to disable)", 0, min_val=0)

    # ── Cold-start detection ───────────────────────────────────────────────────
    _divider()
    print("  [5/7]  COLD-START DETECTION\n")
    print("  Measures the latency of the very first request to each")
    print("  endpoint separately — key metric for serverless comparison.\n")
    config["no_cold_start"] = not _prompt_yn("Enable cold-start measurement?", default=True)

    # ── Dataset ────────────────────────────────────────────────────────────────
    _divider()
    print("  [6/7]  PAYLOAD SOURCE\n")
    print("    1 - Real dataset       (rows from creditcard.csv)  [default]")
    print("    2 - Synthetic payloads (random per-request)")
    while True:
        ds_choice = _prompt("Choose an option", "1")
        if ds_choice in ("1", "2"):
            break
        print("  ✗  Enter 1 or 2.")

    config["dataset"] = None
    if ds_choice == "1":
        path = _prompt("Path to dataset CSV", "./Dataset/creditcard.csv")
        if os.path.isfile(path):
            config["dataset"] = path
        else:
            print(f"  WARNING: File not found: '{path}' - falling back to synthetic payloads.")

    # ── Output ─────────────────────────────────────────────────────────────────
    _divider()
    print("  [7/7]  OUTPUT\n")
    config["output_dir"] = _prompt("Directory for CSV output files", "./output")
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


# ══════════════════════════════════════════════════════════════════════════════
#  CLI (non-interactive fallback)
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fraud Detection API — Performance Tester  (pass --no-interactive to skip wizard)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--no-interactive", action="store_true",
                        help="Skip the wizard and use CLI flags only")
    parser.add_argument("--container",   default=DEFAULT_ENDPOINTS["container"],
                        help="Container base URL (no path)")
    parser.add_argument("--serverless",  default=DEFAULT_ENDPOINTS["serverless"],
                        help="Serverless base URL (no path)")
    parser.add_argument("--predict-path", default=PREDICT_PATH,
                        help=f"Predict endpoint path appended to each base URL (default: {PREDICT_PATH})")
    parser.add_argument("--requests",  "-n", type=int, default=100)
    parser.add_argument("--concurrency", "-c", type=int, default=10)
    parser.add_argument("--warmup",    type=int, default=0)
    parser.add_argument("--timeout",   type=int, default=30)
    parser.add_argument("--dataset",   default=None)
    parser.add_argument("--no-cold-start", action="store_true")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--skip-container",  action="store_true")
    parser.add_argument("--skip-serverless", action="store_true")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    cli = parse_args()

    # ── Choose interactive wizard or straight CLI ──────────────────────────────
    if cli.no_interactive:
        # Normalise the predict path
        predict_path = cli.predict_path
        if not predict_path.startswith("/"):
            predict_path = "/" + predict_path

        cfg = {
            "container":       cli.container,
            "serverless":      cli.serverless,
            "predict_path":    predict_path,
            "requests":        cli.requests,
            "concurrency":     cli.concurrency,
            "warmup":          cli.warmup,
            "timeout":         cli.timeout,
            "dataset":         cli.dataset,
            "no_cold_start":   cli.no_cold_start,
            "output_dir":      cli.output_dir,
            "skip_container":  cli.skip_container,
            "skip_serverless": cli.skip_serverless,
        }
    else:
        cfg = interactive_wizard()

    # ── Banner ─────────────────────────────────────────────────────────────────
    print("\n" + "═" * 62)
    print("  FRAUD DETECTION API — ARCHITECTURE PERFORMANCE TESTER")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("═" * 62 + "\n")

    # ── Load payloads ──────────────────────────────────────────────────────────
    payloads: List[dict] = []
    if cfg.get("dataset"):
        payloads = load_dataset_payloads(cfg["dataset"], max_samples=cfg["requests"] * 2)
    if not payloads:
        payloads = [synthetic_payload() for _ in range(max(cfg["requests"] * 2, 200))]
        if not cfg.get("dataset"):
            print(f"  Using {len(payloads)} synthetic transaction payloads.\n")

    # ── Endpoint map ───────────────────────────────────────────────────────────
    endpoints: Dict[str, str] = {}
    predict_path = cfg.get("predict_path", PREDICT_PATH)
    if not cfg.get("skip_container"):
        base = cfg.get("container", DEFAULT_ENDPOINTS["container"]).rstrip("/")
        endpoints["container"] = base + predict_path
    if not cfg.get("skip_serverless"):
        base = cfg.get("serverless", DEFAULT_ENDPOINTS["serverless"]).rstrip("/")
        endpoints["serverless"] = base + predict_path

    print(f"  Predict path    : {predict_path}")
    for name, url in endpoints.items():
        print(f"  {name:<16}: {url}")
    print()

    if not endpoints:
        sys.exit("ERROR: No endpoints to test.")

    # ── Run tests ──────────────────────────────────────────────────────────────
    os.makedirs(cfg["output_dir"], exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results: List[RequestResult] = []
    summaries:   List[EndpointSummary] = []
    shared_session = make_session()

    for name, url in endpoints.items():
        print(f"\n{'─' * 60}")
        print(f"  TESTING: {name.upper()}")
        print(f"  URL    : {url}")
        print(f"{'─' * 60}")

        if cfg["warmup"] > 0:
            warm_up(shared_session, name, url, payloads, n=cfg["warmup"])

        results, wall_time = load_test(
            endpoint_name=name,
            url=url,
            payloads=payloads,
            n_requests=cfg["requests"],
            concurrency=cfg["concurrency"],
            timeout=cfg["timeout"],
            do_cold_start=not cfg["no_cold_start"],
        )

        all_results.extend(results)
        summary = summarise(results, wall_time, name)
        summaries.append(summary)
        print_summary(summary)

    # ── Comparison ─────────────────────────────────────────────────────────────
    if len(summaries) > 1:
        cmp_path = os.path.join(cfg["output_dir"], f"comparison_{ts}.html")
        print_comparison(summaries, html_path=cmp_path, concurrency=cfg.get("concurrency", 1))

    # ── Export ─────────────────────────────────────────────────────────────────
    raw_path     = os.path.join(cfg["output_dir"], f"results_raw_{ts}.csv")
    summary_path = os.path.join(cfg["output_dir"], f"results_summary_{ts}.csv")

    print(f"\n{'─' * 60}")
    print("  EXPORTING RESULTS")
    export_raw_csv(all_results, raw_path)
    export_summary_csv(summaries, summary_path)
    print(f"{'─' * 60}\n")
    print("  Done. ✓\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Aborted.")
        sys.exit(0)
