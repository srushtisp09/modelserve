import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from collections import Counter
from datetime import datetime

import httpx


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--rps", type=int, default=8)
    parser.add_argument("--duration", type=int, default=90)
    parser.add_argument("--warmup", type=int, default=6)
    args = parser.parse_args()

    env = dict(
        line.split("=", 1)
        for line in Path(".env").read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )

    key = env["API_KEYS"].split(",")[0].strip()
    payload = {"texts": ["ModelServe is amazing!"]}

    results = Counter()
    trace = []
    pending = set()
    dropped = 0

    async with httpx.AsyncClient(
        base_url="http://localhost:8000",
        headers={"X-API-Key": key},
        timeout=15,
    ) as client:

        for _ in range(args.warmup):
            response = await client.post("/v1/predict", json=payload)
            response.raise_for_status()

        async def send(deadline):
            started = time.monotonic()

            record = {
                "timestamp": datetime.now().astimezone().isoformat(),
                "schedule_lag_ms": round((started - deadline) * 1000, 2),
            }

            try:
                response = await client.post(
                    "/v1/predict", json=payload
                )

                record["status"] = str(response.status_code)
                record["client_ms"] = round(
                    (time.monotonic() - started) * 1000, 2
                )

                if response.status_code == 200:
                    try:
                        data = response.json()
                        record["gateway_ms"] = data.get("gateway_latency_ms")
                        record["worker_ms"] = data.get("latency_ms")
                    except ValueError:
                        pass

            except httpx.RequestError as exc:
                record["status"] = type(exc).__name__
                record["client_ms"] = round(
                    (time.monotonic() - started) * 1000, 2
                )

            results[record["status"]] += 1
            trace.append(record)

        started = time.monotonic()

        for i in range(args.rps * args.duration):
            deadline = started + i / args.rps
            await asyncio.sleep(max(0, deadline - time.monotonic()))

            if len(pending) >= 24:
                dropped += 1
                continue

            task = asyncio.create_task(send(deadline))
            pending.add(task)
            task.add_done_callback(pending.discard)

        await asyncio.gather(*pending)

    elapsed = time.monotonic() - started

    latencies = sorted(
        record["client_ms"]
        for record in trace
        if record["status"] == "200"
    )

    def percentile(p):
        if not latencies:
            return None
        return latencies[math.ceil(len(latencies) * p / 100) - 1]

    summary = {
        "label": args.label,
        "target_rps": args.rps,
        "duration_seconds": args.duration,
        "status_counts": dict(results),
        "dropped_requests": dropped,
        "successful_rps": round(results["200"] / elapsed, 2),
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
    }

    output = Path("bench/results")
    output.mkdir(parents=True, exist_ok=True)

    (output / f"{args.label}.json").write_text(
        json.dumps(summary, indent=2)
    )

    (output / f"{args.label}_trace.json").write_text(
        json.dumps(trace, indent=2)
    )

    print(json.dumps(summary, indent=2))

    print("\nFive slowest requests:")
    print(json.dumps(
        sorted(trace, key=lambda r: r["client_ms"], reverse=True)[:5],
        indent=2
    ))


if __name__ == "__main__":
    asyncio.run(main())