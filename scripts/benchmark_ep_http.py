"""Measure warm sequential HTTP search latency on the private research server."""
import argparse
import json
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

QUERIES = [
    "Solid state lithium battery using a ceramic electrolyte",
    "Cooperative autonomous vehicles using predictive control and vehicle communication",
    "Adaptive beamforming and interference mitigation for massive MIMO antennas",
]
MODES = ["abstract", "claims", "combined", "multi"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    url = f"http://127.0.0.1:{args.port}"
    with urllib.request.urlopen(url + "/health", timeout=10) as r:
        health = json.load(r)
    with urllib.request.urlopen(url + "/", timeout=10) as r:
        token = re.search(r"'X-OPA-Token':'([^']+)'", r.read().decode()).group(1)

    def call(query, mode):
        req = urllib.request.Request(url + "/api/search",
            data=json.dumps({"query":query,"mode":mode,"top_k":5}).encode(),
            headers={"Content-Type":"application/json","X-OPA-Token":token})
        started = time.perf_counter()
        with urllib.request.urlopen(req,timeout=120) as r:
            result = json.load(r)
        elapsed = time.perf_counter()-started
        if len(result["results"]) != 5:
            raise RuntimeError("Unexpected result count")
        return {"mode":mode,"query":query,"server_seconds":result["elapsed_seconds"],
                "roundtrip_seconds":elapsed,"ids":[v["publication_id"] for v in result["results"]]}

    warmup = [call(QUERIES[0], mode) for mode in MODES]
    plan = [(q,m) for q in QUERIES for m in MODES for _ in range(args.repeats)]
    random.Random(42).shuffle(plan)
    rows = [call(q,m) for q,m in plan]
    summary = {}
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        summary[mode] = {"requests":len(subset)}
        for key in ("server_seconds","roundtrip_seconds"):
            values = sorted(r[key] for r in subset)
            summary[mode][key] = {"median":statistics.median(values),
                "min":values[0],"max":values[-1],
                "p95_nearest_rank":values[max(0, (95*len(values)+99)//100-1)]}
    result = {"health":health,"seed":42,"repeats":args.repeats,"warmup":warmup,
              "measurements":rows,"summary":summary,
              "note":"Sequential loopback requests, not concurrent load or remote browser latency."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(result,fh,indent=2)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
