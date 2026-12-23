import asyncio

import pytest

from gateway.load_balancer import RoundRobinLoadBalancer


WORKERS = (
    "http://worker1:8001",
    "http://worker2:8001",
)


def test_round_robin():
    async def run():
        lb = RoundRobinLoadBalancer(WORKERS)

        results = [
            await lb.next_worker()
            for _ in range(6)
        ]

        assert results == list(WORKERS) * 3

    asyncio.run(run())


def test_exclude_failed_worker():
    async def run():
        lb = RoundRobinLoadBalancer(WORKERS)

        result = await lb.next_worker(
            exclude={WORKERS[0]}
        )

        assert result == WORKERS[1]

    asyncio.run(run())


def test_single_worker():
    async def run():
        lb = RoundRobinLoadBalancer((WORKERS[0],))

        for _ in range(5):
            assert await lb.next_worker() == WORKERS[0]

    asyncio.run(run())


def test_all_workers_excluded():
    async def run():
        lb = RoundRobinLoadBalancer(WORKERS)

        result = await lb.next_worker(
            exclude=set(WORKERS)
        )

        assert result in WORKERS

    asyncio.run(run())


def test_concurrent_requests():
    async def run():
        lb = RoundRobinLoadBalancer(WORKERS)

        results = await asyncio.gather(
            *(lb.next_worker() for _ in range(100))
        )

        assert results.count(WORKERS[0]) == 50
        assert results.count(WORKERS[1]) == 50

    asyncio.run(run())


def test_empty_worker_list():
    with pytest.raises(ValueError):
        RoundRobinLoadBalancer(())