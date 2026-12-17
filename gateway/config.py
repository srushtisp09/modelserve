"""Environment-backed configuration for the API gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Gateway settings loaded from environment variables."""

    worker_url: str
    api_keys: tuple[str, ...]
    rate_limit_per_minute: int
    upstream_timeout_seconds: float
    max_retries: int


def get_settings() -> Settings:
    """Load and validate gateway settings from the environment."""
    raw_api_keys = os.environ.get("API_KEYS")
    if not raw_api_keys:
        raise ValueError("API_KEYS environment variable is required")

    api_keys = tuple(key.strip() for key in raw_api_keys.split(",") if key.strip())
    if not api_keys:
        raise ValueError("API_KEYS must contain at least one key")

    rate_limit = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60"))
    timeout = float(os.environ.get("UPSTREAM_TIMEOUT_SECONDS", "10"))
    max_retries = int(os.environ.get("MAX_RETRIES", "2"))

    if rate_limit <= 0:
        raise ValueError("RATE_LIMIT_PER_MINUTE must be positive")
    if timeout <= 0:
        raise ValueError("UPSTREAM_TIMEOUT_SECONDS must be positive")
    if max_retries < 0:
        raise ValueError("MAX_RETRIES must be non-negative")

    return Settings(
        worker_url=os.environ.get("WORKER_URL", "http://localhost:8001").rstrip("/"),
        api_keys=api_keys,
        rate_limit_per_minute=rate_limit,
        upstream_timeout_seconds=timeout,
        max_retries=max_retries,
    )