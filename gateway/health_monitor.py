"""Background health monitoring for inference workers."""

from __future__ import annotations

import asyncio
import logging

import httpx

from gateway.load_balancer import RoundRobinLoadBalancer


logger = logging.getLogger("gateway.health")


class WorkerHealthMonitor:

    def __init__(
        self,
        load_balancer: RoundRobinLoadBalancer,
        client: httpx.AsyncClient,
        interval_seconds: float = 5.0,
        timeout_seconds: float = 1.0,
    ):
        self.load_balancer = load_balancer
        self.client = client
        self.interval_seconds = interval_seconds
        self.timeout_seconds = timeout_seconds

    async def check_worker(self, worker_url: str) -> bool:
        generation = await self.load_balancer.get_generation(worker_url)

        try:
            async with asyncio.timeout(self.timeout_seconds):
                response = await self.client.get(
                    f"{worker_url}/health",
                    timeout=self.timeout_seconds,
                )

            healthy = response.status_code == 200

        except (httpx.RequestError, TimeoutError):
            healthy = False

        return await self.load_balancer.apply_probe_result(
            worker_url, healthy, generation
        )

    async def check_all(self) -> dict[str, bool]:

        workers = self.load_balancer.worker_urls

        results = await asyncio.gather(
            *(self.check_worker(worker) for worker in workers)
        )

        return dict(zip(workers, results))

    async def run(self) -> None:

        logger.info("Worker health monitor started")

        try:
            while True:
                await self.check_all()
                await asyncio.sleep(self.interval_seconds)

        finally:
            logger.info("Worker health monitor stopped")
