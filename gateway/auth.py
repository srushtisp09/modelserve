"""API-key authentication dependency for the gateway."""

from __future__ import annotations

import hashlib
import secrets
from typing import Annotated

from fastapi import Header, HTTPException, Request


def authenticate(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str:
    """Validate the API key and return a non-secret stable identity."""
    if x_api_key is None:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    valid = any(
        secrets.compare_digest(x_api_key, configured_key)
        for configured_key in request.app.state.settings.api_keys
    )
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()