import math
import time
from dataclasses import dataclass

import httpx
from prometheus_client.parser import text_string_to_metric_families


@dataclass(frozen=True)
class MetricsSnapshot:
    timestamp: float
    total_requests: float
    healthy_workers: int


class MetricsCollector:

    def __init__(
        self,
        gateway_url="http://localhost:8000",
        timeout=3.0,
    ):
        self.metrics_url = gateway_url.rstrip("/") + "/metrics"
        self.timeout = timeout
        self.previous = None

    async def collect(self):

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(self.metrics_url)
            response.raise_for_status()

        total_requests = 0.0
        healthy_workers = None

        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:

                if sample.name == "gateway_worker_requests_total":
                    total_requests += sample.value

                elif sample.name == "gateway_healthy_workers":
                    healthy_workers = int(sample.value)

        if healthy_workers is None:
            raise ValueError("Gateway health metric is missing")

        if not math.isfinite(total_requests) or total_requests < 0:
            raise ValueError("Invalid request counter")

        return MetricsSnapshot(
            timestamp=time.monotonic(),
            total_requests=total_requests,
            healthy_workers=healthy_workers,
        )

    def calculate_rps(self, current):

        previous = self.previous
        self.previous = current

        if previous is None:
            return None

        elapsed = current.timestamp - previous.timestamp
        requests = current.total_requests - previous.total_requests

        if elapsed <= 0 or requests < 0:
            return None

        return requests / elapsed
