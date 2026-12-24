import pytest

from types import SimpleNamespace
from unittest.mock import AsyncMock
from fastapi.testclient import TestClient


W1 = "http://worker1:8001"
W2 = "http://worker2:8001"

HEADERS = {"X-Admin-Key": "test-admin-key"}


@pytest.fixture
def control_client(monkeypatch):
    monkeypatch.setenv("API_KEYS", "test-api-key")
    monkeypatch.setenv("WORKER_URLS", f"{W1},{W2}")
    monkeypatch.setenv("AUTOSCALER_ADMIN_KEY", "test-admin-key")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")

    from gateway.main import create_app

    app = create_app()
    app.state.health_monitor = SimpleNamespace(
        check_worker=AsyncMock(return_value=True)
    )

    client = TestClient(app)

    try:
        yield client
    finally:
        client.close()


def test_admin_authentication(control_client):
    response = control_client.post(
        "/internal/workers/drain",
        json={"worker_url": W2},
    )

    assert response.status_code == 403


def test_drain_and_resume(control_client):
    response = control_client.post(
        "/internal/workers/drain",
        headers=HEADERS,
        json={"worker_url": W2},
    )

    assert response.status_code == 200, response.text

    status = control_client.get(
        "/internal/workers/status",
        headers=HEADERS,
    ).json()

    assert status[W2]["draining"] is True

    response = control_client.post(
        "/internal/workers/resume",
        headers=HEADERS,
        json={"worker_url": W2},
    )

    assert response.status_code == 200, response.text

    status = control_client.get(
        "/internal/workers/status",
        headers=HEADERS,
    ).json()

    assert status[W2]["draining"] is False


def test_cannot_drain_last_available_worker(control_client):
    response = control_client.post(
        "/internal/workers/drain",
        headers=HEADERS,
        json={"worker_url": W2},
    )

    assert response.status_code == 200

    response = control_client.post(
        "/internal/workers/drain",
        headers=HEADERS,
        json={"worker_url": W1},
    )

    assert response.status_code == 409


def test_invalid_request_body(control_client):
    response = control_client.post(
        "/internal/workers/drain",
        headers=HEADERS,
        json={},
    )

    assert response.status_code == 422
