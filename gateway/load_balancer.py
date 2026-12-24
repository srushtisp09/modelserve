"""Concurrency-safe health-aware round-robin load balancing."""

from __future__ import annotations

import asyncio


class RoundRobinLoadBalancer:

    def __init__(self, worker_urls: tuple[str, ...]):
        if not worker_urls:
            raise ValueError("At least one worker is required")

        self.worker_urls = tuple(worker_urls)
        self._index = 0
        self._probe_failures = {
            worker: 0 for worker in self.worker_urls
        }
        self._draining = set()
        self._inflight = {worker: 0 for worker in self.worker_urls}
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
        reserve: bool = False,
    ) -> str | None:

        excluded = exclude or set()

        async with self._lock:

            for _ in range(len(self.worker_urls)):
                worker = self.worker_urls[self._index]

                self._index = (
                    self._index + 1
                ) % len(self.worker_urls)

                if self._health[worker] and worker not in self._draining and worker not in excluded:
                    if reserve:
                        self._inflight[worker] += 1
                    return worker

            for _ in range(len(self.worker_urls)):
                worker = self.worker_urls[self._index]

                self._index = (
                    self._index + 1
                ) % len(self.worker_urls)

                if self._health[worker] and worker not in self._draining:
                    if reserve:
                        self._inflight[worker] += 1
                    return worker

            return None

    async def release(self, worker):
        async with self._lock:
            self._inflight[worker] -= 1

    async def set_draining(self, worker, draining):
        async with self._lock:
            if worker not in self._health:
                raise KeyError(worker)

            if draining:
                if worker not in self._draining:
                    alternatives = [
                        w for w in self.worker_urls
                        if w != worker
                        and self._health[w]
                        and w not in self._draining
                    ]

                    if not alternatives:
                        raise ValueError("No healthy alternative worker")

                self._draining.add(worker)
            else:
                self._draining.discard(worker)

            return self._inflight[worker]

    async def status_snapshot(self):
        async with self._lock:
            return {
                worker: {
                    "healthy": self._health[worker],
                    "draining": worker in self._draining,
                    "inflight": self._inflight[worker],
                }
                for worker in self.worker_urls
            }

    async def mark_unhealthy(self, worker):
        async with self._lock:
            if worker in self._health:
                self._health[worker] = False
                self._probe_failures[worker] = 0
                self._generation[worker] += 1

    async def mark_healthy(self, worker):
        async with self._lock:
            if worker in self._health:
                self._health[worker] = True
                self._probe_failures[worker] = 0
                self._generation[worker] += 1

    async def get_generation(self, worker):
        async with self._lock:
            return self._generation[worker]

    async def apply_probe_result(
        self, worker, healthy, generation,
        failure_threshold=1,
    ):
        if failure_threshold < 1:
            raise ValueError("Invalid failure threshold")

        async with self._lock:
            if self._generation[worker] == generation:
                if healthy:
                    self._probe_failures[worker] = 0
                    self._health[worker] = True
                else:
                    self._probe_failures[worker] += 1

                    if self._probe_failures[worker] >= failure_threshold:
                        self._health[worker] = False

                self._generation[worker] += 1

            return self._health[worker]

    async def healthy_workers(self) -> tuple[str, ...]:

        async with self._lock:
            return tuple(
                worker
                for worker in self.worker_urls
                if self._health[worker] and worker not in self._draining
            )

    async def health_snapshot(self) -> dict[str, bool]:

        async with self._lock:
            return dict(self._health) 