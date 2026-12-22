"""Run a concurrent HTTP load test against the prediction endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from pathlib import Path

import httpx


SENTENCES = (
    "Hi.",
    "This is a short test.",
    "The weather is pleasant today.",
    "I enjoyed the thoughtful and well-paced story.",
    "The service was slow, but the staff were friendly.",
    "A surprisingly original movie with memorable performances.",
    "The book was difficult to follow because the plot changed direction.",
    "I would recommend this product to anyone looking for a reliable option.",
    "The presentation covered the main ideas clearly and answered every question.",
    "After a long and exhausting journey, the travelers finally reached their destination.",
)


def percentile(values: list[float], percent: float) -> float:
    """Return a linearly interpolated percentile."""
    if not values:
        return 0.0

    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]

    fraction = position - lower_index
    return ordered[lower_index] + (
        ordered[upper_index] - ordered[lower_index]
    ) * fraction


async def worker(
    client: httpx.AsyncClient,
    url: str,
    warmup_end: float,
    measurement_end: float,
) -> tuple[list[float], int]:
    """Send requests until the measurement window ends."""
    latencies_ms: list[float] = []
    errors = 0

    while True:
        request_start = time.perf_counter()
        if request_start >= measurement_end:
            break

        is_measured = request_start >= warmup_end
        try:
            response = await client.post(
                url,
                json={"texts": [random.choice(SENTENCES)]},
            )
            status_code = response.status_code
        except httpx.HTTPError:
            status_code = None

        if is_measured:
            latencies_ms.append((time.perf_counter() - request_start) * 1000)
            if status_code != 200:
                errors += 1

    return latencies_ms, errors


async def run_load_test(args: argparse.Namespace) -> dict[str, object]:
    """Run the load test and return its summary."""
    headers = (
        {"X-API-Key": args.api_key} if args.api_key is not None else None
    )
    limits = httpx.Limits(
        max_connections=args.concurrency * 2,
        max_keepalive_connections=args.concurrency,
    )

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        start = time.perf_counter()
        warmup_end = start + args.warmup
        measurement_end = warmup_end + args.duration
        worker_results = await asyncio.gather(
            *(
                worker(client, args.url, warmup_end, measurement_end)
                for _ in range(args.concurrency)
            )
        )

    latencies_ms = [
        latency
        for worker_latencies, _ in worker_results
        for latency in worker_latencies
    ]
    errors = sum(worker_errors for _, worker_errors in worker_results)
    total_requests = len(latencies_ms)
    elapsed = time.perf_counter() - warmup_end

    results: dict[str, object] = {
        "label": args.label,
        "concurrency": args.concurrency,
        "duration": args.duration,
        "total_requests": total_requests,
        "errors": errors,
        "requests_per_second": total_requests / elapsed,
        "latency_ms": {
            "mean": statistics.mean(latencies_ms) if latencies_ms else 0.0,
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "p99": percentile(latencies_ms, 99),
        },
    }
    return results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="http://localhost:8001/predict",
        help="Prediction endpoint URL",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Number of concurrent workers",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Measurement duration in seconds",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=5.0,
        help="Warmup duration in seconds",
    )
    parser.add_argument(
        "--api-key",
        help="Optional X-API-Key header value",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("bench/results/load.json"),
        help="JSON results file",
    )
    parser.add_argument(
        "--label",
        default="load-test",
        help="Name for this load test run",
    )
    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("--concurrency must be greater than zero")
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")
    if args.warmup < 0:
        parser.error("--warmup must be zero or greater")
    return args


def main() -> None:
    """Run the load test, print the summary, and save it to JSON."""
    args = parse_args()
    results = asyncio.run(run_load_test(args))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()