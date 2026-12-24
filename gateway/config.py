"""Environment-backed configuration for the API gateway."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from urllib.parse import urlsplit


def normalize_url(url: str) -> str:
    url = url.strip().rstrip("/")
    parsed = urlsplit(url)

    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path
    ):
        raise ValueError(f"Invalid worker URL: {url}")

    return url


@dataclass(frozen=True)
class Settings:
    worker_url: str
    api_keys: tuple[str, ...]
    rate_limit_per_minute: int
    upstream_timeout_seconds: float
    max_retries: int
    worker_urls: tuple[str, ...] = ()
    health_check_interval_seconds: float = 5.0
    health_check_timeout_seconds: float = 1.0
    health_check_failure_threshold: int = 2

    def __post_init__(self):
        urls = self.worker_urls or (self.worker_url,)
        urls = tuple(dict.fromkeys(normalize_url(url) for url in urls))

        object.__setattr__(self, "worker_urls", urls)
        object.__setattr__(self, "worker_url", urls[0])


def get_settings() -> Settings:
    raw_api_keys = os.environ.get("API_KEYS")

    if not raw_api_keys:
        raise ValueError("API_KEYS environment variable is required")

    api_keys = tuple(
        key.strip()
        for key in raw_api_keys.split(",")
        if key.strip()
    )

    if not api_keys:
        raise ValueError("API_KEYS must contain at least one key")

    rate_limit = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60"))
    timeout = float(os.environ.get("UPSTREAM_TIMEOUT_SECONDS", "10"))
    max_retries = int(os.environ.get("MAX_RETRIES", "2"))

    health_interval = float(
        os.environ.get("HEALTH_CHECK_INTERVAL_SECONDS", "5")
    )
    health_timeout = float(
        os.environ.get("HEALTH_CHECK_TIMEOUT_SECONDS", "1")
    )

    health_failures = int(
        os.environ.get("HEALTH_CHECK_FAILURE_THRESHOLD", "2")
    )

    if health_failures < 1:
        raise ValueError("Invalid health failure threshold")

    if not math.isfinite(health_interval) or health_interval <= 0:
        raise ValueError("Invalid health check interval")

    if not math.isfinite(health_timeout) or health_timeout <= 0:
        raise ValueError("Invalid health check timeout")

    if rate_limit <= 0:
        raise ValueError("RATE_LIMIT_PER_MINUTE must be positive")

    if timeout <= 0:
        raise ValueError("UPSTREAM_TIMEOUT_SECONDS must be positive")

    if max_retries < 0:
        raise ValueError("MAX_RETRIES must be non-negative")

    raw_worker_urls = os.environ.get("WORKER_URLS")

    if raw_worker_urls is not None:
        worker_urls = tuple(
            url.strip()
            for url in raw_worker_urls.split(",")
            if url.strip()
        )

        if not worker_urls:
            raise ValueError("WORKER_URLS must contain at least one URL")
    else:
        worker_urls = (
            os.environ.get("WORKER_URL", "http://localhost:8001"),
        )

    return Settings(
        worker_url=worker_urls[0],
        worker_urls=worker_urls,
        api_keys=api_keys,
        rate_limit_per_minute=rate_limit,
        upstream_timeout_seconds=timeout,
        max_retries=max_retries,
        health_check_interval_seconds=health_interval,
        health_check_timeout_seconds=health_timeout,
        health_check_failure_threshold=health_failures,
    )