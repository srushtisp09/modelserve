"""FastAPI API gateway for ModelServe."""

from __future__ import annotations

import asyncio
import hmac
import os
import json
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field, StrictStr
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from gateway.auth import authenticate
from gateway.config import Settings, get_settings
from gateway.load_balancer import RoundRobinLoadBalancer
from gateway.health_monitor import WorkerHealthMonitor
from gateway.ratelimit import TokenBucketRateLimiter


logger = logging.getLogger("gateway")

REGISTRY = CollectorRegistry()

REQUEST_COUNT = Counter(
    "gateway_requests_total",
    "Gateway requests by status code",
    ["status_code"],
    registry=REGISTRY,
)

REQUEST_LATENCY = Histogram(
    "gateway_request_latency_seconds",
    "Gateway request latency",
    registry=REGISTRY,
)

UPSTREAM_LATENCY = Histogram(
    "gateway_upstream_latency_seconds",
    "Worker request latency",
    registry=REGISTRY,
)

RATE_LIMITED_COUNT = Counter(
    "gateway_rate_limited_total",
    "Requests rejected by the gateway rate limiter",
    registry=REGISTRY,
)

UPSTREAM_ERROR_COUNT = Counter(
    "gateway_upstream_errors_total",
    "Worker request errors",
    ["error_type"],
    registry=REGISTRY,
)

WORKER_REQUEST_COUNT = Counter(
    "gateway_worker_requests_total",
    "Prediction attempts routed to each worker",
    ["worker"],
    registry=REGISTRY,
)


WORKER_HEALTH = Gauge(
    "gateway_worker_healthy",
    "Worker health status: 1 healthy, 0 unhealthy",
    ["worker"],
    registry=REGISTRY,
)

HEALTHY_WORKER_COUNT = Gauge(
    "gateway_healthy_workers",
    "Number of healthy inference workers",
    registry=REGISTRY,
)


class WorkerControlRequest(BaseModel):
    worker_url: str


class PredictRequest(BaseModel):
    """Request containing a batch of texts."""

    texts: Annotated[list[StrictStr], Field(min_length=1, max_length=64)]


class RequestMetricsMiddleware(BaseHTTPMiddleware):
    """Record request metrics and emit a key-safe request log."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:

        started = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response

        finally:
            elapsed = time.perf_counter() - started

            REQUEST_COUNT.labels(
                status_code=str(status_code)
            ).inc()

            REQUEST_LATENCY.observe(elapsed)

            logger.info(
                "request method=%s path=%s status=%s latency_ms=%.2f",
                request.method,
                request.url.path,
                status_code,
                elapsed * 1000,
            )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:

    settings: Settings = app.state.settings

    app.state.http_client = httpx.AsyncClient(
        timeout=settings.upstream_timeout_seconds,
    )

    app.state.health_client = httpx.AsyncClient(
        timeout=settings.health_check_timeout_seconds,
    )

    monitor = WorkerHealthMonitor(
        load_balancer=app.state.load_balancer,
        client=app.state.health_client,
        interval_seconds=settings.health_check_interval_seconds,
        timeout_seconds=settings.health_check_timeout_seconds,
        failure_threshold=settings.health_check_failure_threshold,
    )

    app.state.health_monitor = monitor
    monitor_task = None

    try:
        for worker in app.state.load_balancer.worker_urls:
            await app.state.load_balancer.mark_unhealthy(worker)

        await monitor.check_all()
        monitor_task = asyncio.create_task(monitor.run())
        yield

    finally:
        if monitor_task is not None:
            monitor_task.cancel()

            with suppress(asyncio.CancelledError):
                await monitor_task

        await app.state.health_client.aclose()
        await app.state.http_client.aclose()


def get_http_client(request: Request) -> httpx.AsyncClient:
    return request.app.state.http_client


def create_app(settings: Settings | None = None) -> FastAPI:

    resolved_settings = settings or get_settings()

    app = FastAPI(lifespan=lifespan)

    app.state.settings = resolved_settings

    app.state.load_balancer = RoundRobinLoadBalancer(
        resolved_settings.worker_urls
    )

    app.state.rate_limiter = TokenBucketRateLimiter(
        resolved_settings.rate_limit_per_minute
    )

    app.add_middleware(RequestMetricsMiddleware)

    @app.post("/v1/predict")
    async def predict(
        payload: PredictRequest,
        identity: Annotated[str, Depends(authenticate)],
        client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    ) -> dict[str, object]:

        try:
            await app.state.rate_limiter.check(identity)

        except HTTPException as exc:
            if exc.status_code == 429:
                RATE_LIMITED_COUNT.inc()
            raise

        started = time.perf_counter()
        last_status = 0
        attempted_workers: set[str] = set()

        for attempt in range(resolved_settings.max_retries + 1):

            worker_url = await app.state.load_balancer.next_worker(
                exclude=attempted_workers,
                reserve=True,
            )

            if worker_url is None:
                raise HTTPException(
                    status_code=503,
                    detail="No healthy inference workers available",
                )

            attempted_workers.add(worker_url)

            WORKER_REQUEST_COUNT.labels(
                worker=worker_url
            ).inc()

            upstream_started = time.perf_counter()

            try:
                response = await client.post(
                    f"{worker_url}/predict",
                    json=payload.model_dump(),
                )

            except httpx.TimeoutException:

                UPSTREAM_LATENCY.observe(
                    time.perf_counter() - upstream_started
                )

                UPSTREAM_ERROR_COUNT.labels(
                    error_type="timeout"
                ).inc()

                raise HTTPException(
                    status_code=504,
                    detail="Worker request timed out",
                ) from None

            except httpx.RequestError:

                UPSTREAM_LATENCY.observe(
                    time.perf_counter() - upstream_started
                )

                UPSTREAM_ERROR_COUNT.labels(
                    error_type="connection"
                ).inc()

                await app.state.load_balancer.mark_unhealthy(
                    worker_url
                )

                if not await app.state.load_balancer.healthy_workers():
                    raise HTTPException(
                        status_code=503,
                        detail="No healthy inference workers available",
                    ) from None

                if attempt < resolved_settings.max_retries:
                    continue

                raise HTTPException(
                    status_code=502,
                    detail="Worker is unavailable",
                ) from None

            else:
                UPSTREAM_LATENCY.observe(
                    time.perf_counter() - upstream_started
                )

            finally:
                await app.state.load_balancer.release(worker_url)

            last_status = response.status_code

            if response.status_code in (502, 503, 504):

                UPSTREAM_ERROR_COUNT.labels(
                    error_type=f"status_{response.status_code}"
                ).inc()

                if attempt < resolved_settings.max_retries:
                    await asyncio.sleep(0.05 * (2 ** attempt))
                    continue

                if response.status_code == 504:
                    raise HTTPException(
                        status_code=504,
                        detail="Worker request timed out",
                    )

                raise HTTPException(
                    status_code=502,
                    detail="Worker request failed",
                )

            if response.status_code != 200:

                UPSTREAM_ERROR_COUNT.labels(
                    error_type=f"status_{response.status_code}"
                ).inc()

                raise HTTPException(
                    status_code=502,
                    detail="Worker returned an unexpected status",
                )

            try:
                worker_json = response.json()

            except (json.JSONDecodeError, ValueError):

                UPSTREAM_ERROR_COUNT.labels(
                    error_type="invalid_json"
                ).inc()

                raise HTTPException(
                    status_code=502,
                    detail="Worker returned invalid JSON",
                ) from None

            if not isinstance(worker_json, dict):

                UPSTREAM_ERROR_COUNT.labels(
                    error_type="invalid_json"
                ).inc()

                raise HTTPException(
                    status_code=502,
                    detail="Worker returned invalid JSON",
                )

            worker_json["gateway_latency_ms"] = round(
                (time.perf_counter() - started) * 1000,
                2,
            )

            return worker_json

        raise HTTPException(
            status_code=502,
            detail=f"Worker request failed with status {last_status}",
        )

    def authorize_admin(request: Request):
        expected = os.environ.get("AUTOSCALER_ADMIN_KEY", "")
        supplied = request.headers.get("X-Admin-Key", "")

        if not expected or not hmac.compare_digest(
            expected.encode(), supplied.encode()
        ):
            raise HTTPException(status_code=403, detail="Forbidden")


    @app.get("/internal/workers/status", include_in_schema=False)
    async def worker_status(request: Request):
        authorize_admin(request)
        return await app.state.load_balancer.status_snapshot()

    @app.post("/internal/workers/drain", include_in_schema=False)
    async def drain_worker(target: WorkerControlRequest, request: Request):
        authorize_admin(request)

        try:
            inflight = await app.state.load_balancer.set_draining(
                target.worker_url, True
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown worker")
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

        return {"draining": True, "inflight": inflight}

    @app.post("/internal/workers/resume", include_in_schema=False)
    async def resume_worker(target: WorkerControlRequest, request: Request):
        authorize_admin(request)

        if target.worker_url not in app.state.load_balancer.worker_urls:
            raise HTTPException(status_code=404, detail="Unknown worker")

        healthy = await app.state.health_monitor.check_worker(
            target.worker_url, strict=True
        )

        if not healthy:
            raise HTTPException(status_code=409, detail="Worker not ready")

        await app.state.load_balancer.set_draining(
            target.worker_url, False
        )

        return {"draining": False}

    @app.get("/health")
    async def health() -> dict[str, str]:

        healthy = await app.state.load_balancer.healthy_workers()

        return {
            "status": "ok" if healthy else "degraded"
        }

    @app.get("/metrics")
    async def metrics() -> Response:

        snapshot = await app.state.load_balancer.health_snapshot()

        for worker_url, healthy in snapshot.items():
            WORKER_HEALTH.labels(worker=worker_url).set(int(healthy))

        HEALTHY_WORKER_COUNT.set(sum(snapshot.values()))

        return Response(
            content=generate_latest(REGISTRY),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    return app


app = create_app() 