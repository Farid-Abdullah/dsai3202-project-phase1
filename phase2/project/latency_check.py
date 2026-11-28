"""latency_check.py - client-observed latency of the endpoint, measured from this VM.

    python3 phase2/project/latency_check.py [--n 200] [--target-ms 1000]

Same target as Lab-10 send_100.sh: p95 <= 1,000 ms for one row per request, measured at the client (network +
Azure gateway + score.py + model; train.py's latency_p95_ms is model compute only). Simplified from send_100.sh:
sequential requests, no traffic switching (one deployment). Also times 100-row batches for throughput.
"""
import argparse
import statistics
import time

from p2_common import MODEL, Endpoint, deployed_version, load_fixed_inputs, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--target-ms", type=float, default=1000)
    a = ap.parse_args()
    ep = Endpoint()
    version = deployed_version(ep.name)
    rows = load_fixed_inputs()["data"]
    ep.post({"data": rows[:1]})                                   # warm-up, not counted
    ms, fails = [], 0
    for i in range(a.n):
        status, _, _, t = ep.post({"data": [rows[i % len(rows)]]})
        fails += status != 200
        ms.append(t)
    q = statistics.quantiles(ms, n=100)
    batch = [ep.post({"data": rows[s:s + 100]})[3] for _ in range(2) for s in range(0, 500, 100)]
    res = {"model": f"{MODEL}:{version}", "what": "client-observed, one row per request, sequential, from this VM",
           "requests": a.n, "failures": fails, "p50_ms": round(q[49], 1), "p95_ms": round(q[94], 1),
           "p99_ms": round(q[98], 1), "max_ms": round(max(ms), 1), "target_p95_ms": a.target_ms,
           "target_met": q[94] <= a.target_ms and fails == 0,
           "batch_100_rows_mean_ms": round(statistics.mean(batch), 1),
           "batch_rows_per_second": round(100 / (statistics.mean(batch) / 1000), 1),
           "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    save("latency.json", res)
    print(f"{a.n} single-row requests, {fails} failed: p50 {res['p50_ms']} ms, p95 {res['p95_ms']} ms "
          f"(target {a.target_ms:.0f}) -> {'met' if res['target_met'] else 'NOT met'}")
    print(f"100-row batches: {res['batch_100_rows_mean_ms']} ms each, about {res['batch_rows_per_second']} rows/s")


if __name__ == "__main__":
    main()
