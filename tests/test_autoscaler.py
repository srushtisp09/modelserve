import asyncio

import httpx
import pytest

from autoscaler.metrics import MetricsCollector, MetricsSnapshot
from autoscaler.policy import ScalingAction, ScalingConfig, ScalingPolicy


def test_sustained_high_traffic():
    policy = ScalingPolicy()

    assert policy.evaluate(8, 1, now=0) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=9) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=10) == ScalingAction.SCALE_UP


def test_sustained_low_traffic():
    policy = ScalingPolicy()

    assert policy.evaluate(0, 2, now=0) == ScalingAction.HOLD
    assert policy.evaluate(0, 2, now=29) == ScalingAction.HOLD
    assert policy.evaluate(0, 2, now=30) == ScalingAction.SCALE_DOWN


def test_interrupted_high_traffic():
    policy = ScalingPolicy()

    assert policy.evaluate(8, 1, now=0) == ScalingAction.HOLD
    assert policy.evaluate(3, 1, now=5) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=6) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=15) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=16) == ScalingAction.SCALE_UP


def test_minimum_capacity():
    policy = ScalingPolicy()

    policy.evaluate(0, 1, now=0)
    assert policy.evaluate(0, 1, now=100) == ScalingAction.HOLD


def test_maximum_capacity():
    policy = ScalingPolicy()

    policy.evaluate(100, 2, now=0)
    assert policy.evaluate(100, 2, now=100) == ScalingAction.HOLD


def test_below_minimum_capacity():
    policy = ScalingPolicy()

    assert policy.evaluate(0, 0, now=0) == ScalingAction.SCALE_UP


def test_cooldown():
    policy = ScalingPolicy(ScalingConfig(cooldown_seconds=60))
    policy.record_scaling(now=0)

    assert policy.evaluate(8, 1, now=1) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=11) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=59) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=60) == ScalingAction.SCALE_UP


@pytest.mark.parametrize("invalid", [None, -1, float("nan"), float("inf")])
def test_invalid_metrics_reset_policy(invalid):
    policy = ScalingPolicy()

    policy.evaluate(8, 1, now=0)
    assert policy.evaluate(invalid, 1, now=9) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=10) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=19) == ScalingAction.HOLD
    assert policy.evaluate(8, 1, now=20) == ScalingAction.SCALE_UP


def mock_metrics(monkeypatch, body, status=200):
    original_client = httpx.AsyncClient

    def handler(request):
        assert request.url.path == "/metrics"
        return httpx.Response(status, text=body)

    def client_factory(**kwargs):
        return original_client(
            transport=httpx.MockTransport(handler),
            **kwargs
        )

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)


def test_collect_worker_counters(monkeypatch):
    mock_metrics(monkeypatch, '''
# TYPE gateway_worker_requests_total counter
gateway_worker_requests_total{worker="worker1"} 12
gateway_worker_requests_total{worker="worker2"} 8
# TYPE gateway_healthy_workers gauge
gateway_healthy_workers 2
'''.strip())

    snapshot = asyncio.run(MetricsCollector().collect())

    assert snapshot.total_requests == 20
    assert snapshot.healthy_workers == 2


def test_missing_health_metric(monkeypatch):
    mock_metrics(monkeypatch, "gateway_worker_requests_total 10")

    with pytest.raises(ValueError, match="health metric"):
        asyncio.run(MetricsCollector().collect())


def test_metrics_http_failure(monkeypatch):
    mock_metrics(monkeypatch, "", status=503)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(MetricsCollector().collect())


def test_rps_calculation():
    collector = MetricsCollector()

    assert collector.calculate_rps(MetricsSnapshot(0, 100, 2)) is None
    assert collector.calculate_rps(MetricsSnapshot(5, 140, 2)) == 8.0


def test_counter_reset():
    collector = MetricsCollector()

    collector.calculate_rps(MetricsSnapshot(0, 100, 2))
    assert collector.calculate_rps(MetricsSnapshot(5, 10, 2)) is None
    assert collector.calculate_rps(MetricsSnapshot(10, 50, 2)) == 8.0


@pytest.mark.parametrize("timestamp", [0, -1])
def test_invalid_elapsed_time(timestamp):
    collector = MetricsCollector()

    collector.calculate_rps(MetricsSnapshot(0, 100, 2))
    assert collector.calculate_rps(
        MetricsSnapshot(timestamp, 120, 2)
    ) is None
