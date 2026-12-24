import asyncio
import httpx

from gateway.load_balancer import RoundRobinLoadBalancer
from gateway.health_monitor import WorkerHealthMonitor
from autoscaler.policy import AvailabilityGuard, ScalingAction

W1 = "http://worker1:8001"


def test_probe_threshold_and_recovery():
    async def run():
        responses = iter([503, 503, 200])

        async def handler(request):
            return httpx.Response(next(responses))

        lb = RoundRobinLoadBalancer((W1,))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            monitor = WorkerHealthMonitor(
                lb, client, failure_threshold=2
            )

            assert await monitor.check_worker(W1) is True
            assert await monitor.check_worker(W1) is False
            assert await monitor.check_worker(W1) is True

    asyncio.run(run())


def test_success_resets_failure_streak():
    async def run():
        lb = RoundRobinLoadBalancer((W1,))

        for healthy in [False, True, False]:
            generation = await lb.get_generation(W1)

            assert await lb.apply_probe_result(
                W1, healthy, generation, failure_threshold=2
            ) is True

    asyncio.run(run())


def test_strict_probe_rejects_transient_failure():
    async def run():
        lb = RoundRobinLoadBalancer((W1,))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(503)
            )
        ) as client:
            monitor = WorkerHealthMonitor(
                lb, client, failure_threshold=2
            )

            assert await monitor.check_worker(
                W1, strict=True
            ) is False

    asyncio.run(run())


def test_stale_failure_does_not_increment_streak():
    async def run():
        lb = RoundRobinLoadBalancer((W1,))

        old_generation = await lb.get_generation(W1)
        await lb.mark_healthy(W1)

        assert await lb.apply_probe_result(
            W1, False, old_generation, failure_threshold=2
        ) is True

        generation = await lb.get_generation(W1)

        assert await lb.apply_probe_result(
            W1, False, generation, failure_threshold=2
        ) is True

    asyncio.run(run())


def test_emergency_scale_up():
    guard = AvailabilityGuard()

    assert guard.adjust(
        ScalingAction.HOLD, 1, 0, 2
    ) == ScalingAction.HOLD

    assert guard.adjust(
        ScalingAction.HOLD, 1, 0, 2
    ) == ScalingAction.SCALE_UP

    assert guard.adjust(
        ScalingAction.HOLD, 2, 0, 2
    ) == ScalingAction.HOLD


def test_scale_down_protection():
    guard = AvailabilityGuard()

    assert guard.adjust(
        ScalingAction.SCALE_DOWN, 2, 1, 2
    ) == ScalingAction.HOLD

    assert guard.adjust(
        ScalingAction.SCALE_DOWN, 2, 2, 2
    ) == ScalingAction.SCALE_DOWN
