import asyncio

import httpx

from gateway.load_balancer import RoundRobinLoadBalancer
from gateway.health_monitor import WorkerHealthMonitor


W1 = "http://worker1:8001"
W2 = "http://worker2:8001"


def test_unhealthy_worker_is_skipped():

    async def run():
        lb = RoundRobinLoadBalancer((W1, W2))

        await lb.mark_unhealthy(W1)

        for _ in range(10):
            assert await lb.next_worker() == W2

    asyncio.run(run())


def test_all_workers_unhealthy():

    async def run():
        lb = RoundRobinLoadBalancer((W1, W2))

        await lb.mark_unhealthy(W1)
        await lb.mark_unhealthy(W2)

        assert await lb.next_worker() is None
        assert await lb.healthy_workers() == ()

    asyncio.run(run())


def test_worker_recovery():

    async def run():
        lb = RoundRobinLoadBalancer((W1, W2))

        await lb.mark_unhealthy(W1)
        await lb.mark_healthy(W1)

        results = [
            await lb.next_worker()
            for _ in range(4)
        ]

        assert results == [W1, W2, W1, W2]

    asyncio.run(run())


def test_stale_probe_cannot_restore_failed_worker():

    async def run():
        lb = RoundRobinLoadBalancer((W1, W2))

        generation = await lb.get_generation(W1)

        await lb.mark_unhealthy(W1)

        result = await lb.apply_probe_result(
            W1, True, generation
        )

        assert result is False
        assert await lb.next_worker() == W2

    asyncio.run(run())


def test_monitor_detects_failure_and_recovery():

    async def run():
        states = {W1: True, W2: True}

        async def handler(request):
            worker = str(request.url).removesuffix("/health")
            return httpx.Response(
                200 if states[worker] else 503
            )

        lb = RoundRobinLoadBalancer((W1, W2))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:

            monitor = WorkerHealthMonitor(lb, client)

            assert await monitor.check_all() == {
                W1: True,
                W2: True,
            }

            states[W1] = False

            assert await monitor.check_all() == {
                W1: False,
                W2: True,
            }

            assert await lb.next_worker() == W2

            states[W1] = True

            assert await monitor.check_all() == {
                W1: True,
                W2: True,
            }

    asyncio.run(run())


def test_monitor_handles_connection_failure():

    async def run():

        async def handler(request):
            raise httpx.ConnectError(
                "Worker unavailable",
                request=request,
            )

        lb = RoundRobinLoadBalancer((W1,))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:

            monitor = WorkerHealthMonitor(lb, client)

            assert await monitor.check_all() == {
                W1: False,
            }

            assert await lb.next_worker() is None

    asyncio.run(run())


def test_monitor_handles_timeout():

    async def run():

        async def handler(request):
            await asyncio.sleep(1)
            return httpx.Response(200)

        lb = RoundRobinLoadBalancer((W1,))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:

            monitor = WorkerHealthMonitor(
                lb,
                client,
                timeout_seconds=0.01,
            )

            assert await monitor.check_all() == {
                W1: False,
            }

    asyncio.run(run())