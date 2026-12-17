"""In-memory token-bucket rate limiting."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass

from fastapi import HTTPException


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucketRateLimiter:
    """Rate-limit API-key identities with a per-key token bucket."""

    def __init__(self, limit_per_minute: int) -> None:
        self._capacity = float(limit_per_minute)
        self._refill_per_second = limit_per_minute / 60.0
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    async def check(self, identity: str) -> None:
        """Consume one token or raise a 429 response."""
        now = time.monotonic()
        async with self._lock:
            bucket = self._buckets.get(identity)
            if bucket is None:
                bucket = _Bucket(tokens=self._capacity, updated_at=now)
                self._buckets[identity] = bucket

            elapsed = max(0.0, now - bucket.updated_at)
            bucket.tokens = min(
                self._capacity,
                bucket.tokens + elapsed * self._refill_per_second,
            )
            bucket.updated_at = now

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return

            retry_after = math.ceil((1.0 - bucket.tokens) / self._refill_per_second)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )