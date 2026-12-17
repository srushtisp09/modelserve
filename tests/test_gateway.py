"""Tests for the ModelServe API gateway."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def app_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Create fresh gateway apps with test environment settings."""
    monkeypatch.setenv("API_KEYS", "valid-key,second-key")
    monkeypatch.setenv("WORKER_URL", "http://worker.test")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    monkeypatch.setenv("UPSTREAM_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("MAX_RETRIES", "2")

    from gateway.config import get_settings
    from gateway.main import create_app

    def factory(rate_limit: int = 60, max_retries: int = 2) -> Any:
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", str(rate_limit))
        monkeypatch.setenv("MAX_RETRIES", str(max_retries))
        return create_app(get_settings())

    return factory


@asynccontextmanager
async def _mock_client(
    app: Any,
    handler: Any,
) -> AsyncIterator[httpx.AsyncClient]:
    """Provide a mock worker client to a gateway app."""
    from gateway.main import get_http_client

    mock_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=app.state.settings.worker_url,
    )
    app.dependency_overrides[get_http_client] = lambda: mock_client
    try:
        yield mock_client
    finally:
        app.dependency_overrides.clear()
        await mock_client.aclose()


def _test_client(app: Any, handler: Any) -> tuple[TestClient, httpx.AsyncClient]:
    """Build a TestClient and a mock worker client."""
    from gateway.main import get_http_client

    mock_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=app.state.settings.worker_url,
    )
    app.dependency_overrides[get_http_client] = lambda: mock_client
    return TestClient(app), mock_client


def _close_client(client: httpx.AsyncClient) -> None:
    asyncio.run(client.aclose())


def test_missing_api_key_returns_401(app_factory: Any) -> None:
    app = app_factory()

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("worker should not be called")

    test_client, mock_client = _test_client(app, handler)
    try:
        response = test_client.post("/v1/predict", json={"texts": ["hello"]})
        assert response.status_code == 401
    finally:
        test_client.close()
        _close_client(mock_client)


def test_wrong_api_key_returns_401(app_factory: Any) -> None:
    app = app_factory()

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("worker should not be called")

    test_client, mock_client = _test_client(app, handler)
    try:
        response = test_client.post(
            "/v1/predict",
            headers={"X-API-Key": "wrong-key"},
            json={"texts": ["hello"]},
        )
        assert response.status_code == 401
    finally:
        test_client.close()
        _close_client(mock_client)


def test_valid_key_forwards_and_returns_latency(app_factory: Any) -> None:
    app = app_factory()
    seen_request: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_request["path"] = request.url.path
        seen_request["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [{"label": "POSITIVE"}]})

    test_client, mock_client = _test_client(app, handler)
    try:
        response = test_client.post(
            "/v1/predict",
            headers={"X-API-Key": "valid-key"},
            json={"texts": ["hello"]},
        )
        assert response.status_code == 200
        assert seen_request == {
            "path": "/predict",
            "body": {"texts": ["hello"]},
        }
        assert response.json()["results"] == [{"label": "POSITIVE"}]
        assert isinstance(response.json()["gateway_latency_ms"], float)
    finally:
        test_client.close()
        _close_client(mock_client)


def test_empty_texts_returns_422(app_factory: Any) -> None:
    app = app_factory()

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("worker should not be called")

    test_client, mock_client = _test_client(app, handler)
    try:
        response = test_client.post(
            "/v1/predict",
            headers={"X-API-Key": "valid-key"},
            json={"texts": []},
        )
        assert response.status_code == 422
    finally:
        test_client.close()
        _close_client(mock_client)


def test_exceeding_rate_limit_returns_429(app_factory: Any) -> None:
    app = app_factory(rate_limit=2)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    test_client, mock_client = _test_client(app, handler)
    try:
        headers = {"X-API-Key": "valid-key"}
        assert test_client.post(
            "/v1/predict", headers=headers, json={"texts": ["one"]}
        ).status_code == 200
        assert test_client.post(
            "/v1/predict", headers=headers, json={"texts": ["two"]}
        ).status_code == 200
        response = test_client.post(
            "/v1/predict", headers=headers, json={"texts": ["three"]}
        )
        assert response.status_code == 429
        assert response.headers["Retry-After"]
    finally:
        test_client.close()
        _close_client(mock_client)


def test_retries_503_twice_then_succeeds(app_factory: Any) -> None:
    app = app_factory()
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"results": ["ok"]})

    test_client, mock_client = _test_client(app, handler)
    try:
        response = test_client.post(
            "/v1/predict",
            headers={"X-API-Key": "valid-key"},
            json={"texts": ["hello"]},
        )
        assert response.status_code == 200
        assert attempts == 3
        assert response.json()["results"] == ["ok"]
    finally:
        test_client.close()
        _close_client(mock_client)


def test_worker_always_fails_returns_502(app_factory: Any) -> None:
    app = app_factory()
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503)

    test_client, mock_client = _test_client(app, handler)
    try:
        response = test_client.post(
            "/v1/predict",
            headers={"X-API-Key": "valid-key"},
            json={"texts": ["hello"]},
        )
        assert response.status_code == 502
        assert attempts == 3
        assert "Worker" in response.json()["detail"]
    finally:
        test_client.close()
        _close_client(mock_client)
