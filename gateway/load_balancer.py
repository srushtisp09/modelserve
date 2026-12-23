"""Concurrency-safe round-robin worker selection."""

from __future__ import annotations

import asyncio


class RoundRobinLoadBalancer:
    """Distribute inference requests across multiple workers."""

    def __init__(self, worker_urls: tuple[str, ...]):
        if not worker_urls:
            raise ValueError("At least one worker is required")

        self.worker_urls = tuple(worker_urls)
        self._index = 0
        self._lock = asyncio.Lock()

    async def next_worker(
        self,
        exclude: set[str] | None = None,
    ) -> str:
        """Select the next worker, avoiding attempted workers when possible."""

        excluded = exclude or set()

        async with self._lock:
            for _ in range(len(self.worker_urls)):
                worker = self.worker_urls[self._index]

                self._index = (
                    self._index + 1
                ) % len(self.worker_urls)

                if worker not in excluded:
                    return worker

            # Fallback when all workers have been attempted.
            worker = self.worker_urls[self._index]

            self._index = (
                self._index + 1
            ) % len(self.worker_urls)

            return worker