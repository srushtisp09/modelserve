import asyncio
import logging
import time
import httpx

from autoscaler.metrics import MetricsCollector
from autoscaler.policy import (
    ScalingPolicy, ScalingAction, AvailabilityGuard
)
from autoscaler.docker_controller import DockerController

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("autoscaler")


async def get_status(client):
    response = await client.get("/internal/workers/status")
    response.raise_for_status()
    return response.json()


async def resume_worker(client, worker):
    response = await client.post(
        "/internal/workers/resume",
        json={"worker_url": f"http://{worker}:8001"},
    )

    if response.status_code == 409:
        return False

    response.raise_for_status()
    return True


async def drain_and_stop(client, controller, worker):
    url = f"http://{worker}:8001"

    response = await client.post(
        "/internal/workers/drain",
        json={"worker_url": url},
    )

    if response.status_code == 409:
        return False

    response.raise_for_status()
    stopped = False

    try:
        deadline = time.monotonic() + 30

        while time.monotonic() < deadline:
            status = await get_status(client)

            alternative = any(
                name != url
                and state["healthy"]
                and not state["draining"]
                for name, state in status.items()
            )

            if not alternative:
                return False

            if status[url]["inflight"] == 0:
                await controller.stop_worker(worker)
                stopped = True
                return True

            await asyncio.sleep(1)

        logger.warning("Drain timed out; cancelling scale-down")
        return False

    finally:
        if not stopped:
            await resume_worker(client, worker)


async def main():
    collector = MetricsCollector()
    policy = ScalingPolicy()
    guard = AvailabilityGuard()
    controller = DockerController()

    env = dict(
        line.split("=", 1)
        for line in (controller.root / ".env").read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )

    admin_key = env["AUTOSCALER_ADMIN_KEY"].strip()

    async with httpx.AsyncClient(
        base_url="http://localhost:8000",
        headers={"X-Admin-Key": admin_key},
        timeout=5,
    ) as client:

        logger.info("ModelServe autoscaler started")

        while True:
            try:
                snapshot = await collector.collect()
                rps = collector.calculate_rps(snapshot)
                running = await controller.running_workers()
                status = await get_status(client)

                for worker in running:
                    url = f"http://{worker}:8001"

                    if status[url]["draining"]:
                        if await resume_worker(client, worker):
                            logger.info("REACTIVATED: %s", worker)

                status = await get_status(client)

                routable = sum(
                    state["healthy"] and not state["draining"]
                    for worker in running
                    for state in [status[f"http://{worker}:8001"]]
                )

                action = guard.adjust(
                    policy.evaluate(rps, len(running)),
                    running=len(running),
                    routable=routable,
                    maximum=policy.config.max_workers,
                )

                if routable == 0:
                    logger.warning("No routable inference workers")

                logger.info(
                    "RPS=%s | Running=%s | Healthy=%s | Action=%s",
                    round(rps, 2) if rps is not None else "N/A",
                    len(running),
                    snapshot.healthy_workers,
                    action.value,
                )

                if action == ScalingAction.SCALE_UP:
                    worker = await controller.scale_up()

                    if worker:
                        policy.record_scaling()
                        logger.info("SCALED UP: %s", worker)

                elif action == ScalingAction.SCALE_DOWN:
                    if "worker2" in running and len(running) > 1:
                        if await drain_and_stop(
                            client, controller, "worker2"
                        ):
                            policy.record_scaling()
                            logger.info("SCALED DOWN: worker2")

            except Exception:
                logger.exception("Autoscaler iteration failed")
                collector.previous = None
                policy.high_since = None
                policy.low_since = None
                guard.reset()

            await asyncio.sleep(5)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Autoscaler stopped")
