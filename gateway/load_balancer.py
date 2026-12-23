"""Concurrency-safe health-aware round-robin load balancing."""

from __future__ import annotations

import asyncio


class RoundRobinLoadBalancer:

    def __init__(self, worker_urls: tuple[str, ...]):
        if not worker_urls:
            raise ValueError("At least one worker is required")

        self.worker_urls = tuple(worker_urls)
        self._index = 0
        self._lock = asyncio.Lock()

        self._health = {
            worker: True for worker in self.worker_urls
        }

        self._generation = {
            worker: 0 for worker in self.worker_urls
        }

    async def next_worker(
        self,
        exclude: set[str] | None = None,
    ) -> str | None:

        excluded = exclude or set()

        async with self._lock:

            for _ in range(len(self.worker_urls)):
                worker = self.worker_urls[self._index]

                self._index = (
                    self._index + 1
                ) % len(self.worker_urls)

                if self._health[worker] and worker not in excluded:
                    return worker

            for _ in range(len(self.worker_urls)):
                worker = self.worker_urls[self._index]

                self._index = (
                    self._index + 1
                ) % len(self.worker_urls)

                if self._health[worker]:
                    return worker

            return None

    async def mark_unhealthy(self, worker: str) -> None:

        async with self._lock:
            if worker in self._health:
                self._health[worker] = False
                self._generation[worker] += 1

    async def mark_healthy(self, worker: str) -> None:

        async with self._lock:
            if worker in self._health:
                self._health[worker] = True
                self._generation[worker] += 1

    async def get_generation(self, worker: str) -> int:

        async with self._lock:
            return self._generation[worker]

    async def apply_probe_result(
        self,
        worker: str,
        healthy: bool,
        generation: int,
    ) -> bool:

        async with self._lock:

            if self._generation[worker] == generation:
                self._health[worker] = healthy
                self._generation[worker] += 1

            return self._health[worker]

    async def healthy_workers(self) -> tuple[str, ...]:

        async with self._lock:
            return tuple(
                worker
                for worker in self.worker_urls
                if self._health[worker]
            )

    async def health_snapshot(self) -> dict[str, bool]:

        async with self._lock:
            return dict(self._health) 