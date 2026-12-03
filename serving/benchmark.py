"""Empirical latency / throughput profiling.

Start the API first (uvicorn serving.app:app --port 8000), then:
    python -m serving.benchmark --n 1000 --concurrency 8
Writes reports/benchmark.json and reports/latency_hist.png.

What is measured
  1. In-process model latency (predict_proba on one row)   -> the model's share
  2. Sequential client->API latency, keep-alive connection   -> p50/p95/p99
  3. Concurrent load (thread pool)                           -> p50/p95/p99 + req/s
  4. /predict/batch with 100 records per call                -> latency per call
  5. Vectorised batch scoring throughput at several sizes    -> records/sec
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from serving.model_service import ModelService  # noqa: E402
from src.config import DATA_DIR, ID_COL, RAW_FEATURE_COLS, REPORT_DIR  # noqa: E402


def pct(arr) -> dict:
    a = np.asarray(arr)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3)}


def load_payloads(n: int) -> list[dict]:
    test = pd.read_csv(DATA_DIR / "processed" / "test.csv")
    rows = test[[ID_COL] + RAW_FEATURE_COLS].sample(n=n, replace=True, random_state=0)
    rows = rows.astype(object).where(rows.notna(), None)
    return rows.to_dict(orient="records")


def sequential(url: str, payloads: list[dict], warmup: int) -> tuple[list[float], list[float]]:
    client_ms, server_ms = [], []
    with httpx.Client(base_url=url, timeout=10) as c:
        for p in payloads[:warmup]:
            c.post("/predict", json=p)
        for p in payloads:
            t = time.perf_counter()
            r = c.post("/predict", json=p)
            client_ms.append((time.perf_counter() - t) * 1000)
            r.raise_for_status()
            server_ms.append(float(r.headers["X-Process-Time-ms"]))
    return client_ms, server_ms


def concurrent(url: str, payloads: list[dict], workers: int) -> tuple[list[float], float, int]:
    local = threading.local()  # one keep-alive connection per worker thread

    def one(p):
        if not hasattr(local, "client"):
            local.client = httpx.Client(base_url=url, timeout=30)
        t = time.perf_counter()
        r = local.client.post("/predict", json=p)
        return (time.perf_counter() - t) * 1000, r.status_code

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, payloads))
    wall = time.perf_counter() - t0
    errors = sum(1 for _, s in res if s != 200)
    return [ms for ms, _ in res], len(payloads) / wall, errors


def batch_endpoint(url: str, payloads: list[dict], size: int, calls: int) -> list[float]:
    out = []
    with httpx.Client(base_url=url, timeout=30) as c:
        for i in range(calls + 3):
            chunk = [payloads[(i * size + j) % len(payloads)] for j in range(size)]
            t = time.perf_counter()
            c.post("/predict/batch", json={"records": chunk}).raise_for_status()
            if i >= 3:  # first 3 are warm-up
                out.append((time.perf_counter() - t) * 1000)
    return out


def offline_throughput(service: ModelService) -> dict:
    test = pd.read_csv(DATA_DIR / "processed" / "test.csv")[RAW_FEATURE_COLS]
    results = {}
    for size in (1, 10, 100, 1_000, 10_000, 100_000):
        df = test.sample(n=size, replace=True, random_state=1).reset_index(drop=True)
        reps = max(3, min(200, 20_000 // size))
        service.score_frame(df)  # warm
        t = time.perf_counter()
        for _ in range(reps):
            service.score_frame(df)
        per_call = (time.perf_counter() - t) / reps
        results[str(size)] = {"ms_per_call": round(per_call * 1000, 3),
                              "records_per_sec": round(size / per_call, 1)}
    one = test.iloc[[0]]
    model = service.model
    lat = []
    for _ in range(300):
        t = time.perf_counter()
        model.predict_proba(one)
        lat.append((time.perf_counter() - t) * 1000)
    return {"by_batch_size": results, "single_row_model_predict_ms": pct(lat[20:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--label", default="model")
    ap.add_argument("--skip-offline", action="store_true")
    args = ap.parse_args()

    payloads = load_payloads(args.n)
    health = httpx.get(f"{args.url}/health").json()
    seq_client, seq_server = sequential(args.url, payloads, args.warmup)
    conc_ms, rps, errors = concurrent(args.url, payloads, args.concurrency)
    batch_ms = batch_endpoint(args.url, payloads, size=100, calls=50)

    report = {
        "label": args.label, "health": health,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "cpu_count": os.cpu_count(), "server": "uvicorn, 1 worker"},
        "sequential_client_ms": pct(seq_client), "sequential_server_ms": pct(seq_server),
        "concurrent": {"workers": args.concurrency, "client_ms": pct(conc_ms),
                       "throughput_req_per_sec": round(rps, 1), "errors": errors},
        "batch_endpoint_100_records_ms": pct(batch_ms),
    }
    if not args.skip_offline:
        report["offline_vectorised"] = offline_throughput(ModelService().load())

    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f"benchmark_{args.label}.json"
    out.write_text(json.dumps(report, indent=2))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(seq_client, bins=60, color="#3b6ea5", alpha=0.85)
    for q, ls in ((50, "-"), (95, "--"), (99, ":")):
        v = np.percentile(seq_client, q)
        ax.axvline(v, color="crimson", ls=ls, lw=1.2, label=f"p{q} = {v:.1f} ms")
    ax.set_xlabel("End-to-end request latency (ms), sequential")
    ax.set_ylabel("Requests")
    ax.set_title(f"/predict latency over {len(seq_client)} requests ({args.label})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"latency_hist_{args.label}.png", dpi=160)
    print(json.dumps({k: v for k, v in report.items() if k != "health"}, indent=2))


if __name__ == "__main__":
    main()
