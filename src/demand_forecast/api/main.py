from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import RequestResponseEndpoint

from demand_forecast import __version__
from demand_forecast.api.container import ServiceContainer
from demand_forecast.api.errors import register_exception_handlers
from demand_forecast.api.routes.forecast import router as forecast_router
from demand_forecast.api.routes.system import router as system_router
from demand_forecast.application.services.forecast import ForecastService
from demand_forecast.config import Settings, get_settings
from demand_forecast.infrastructure.artifacts import LocalModelArtifactRepository
from demand_forecast.infrastructure.clock import SystemClock
from demand_forecast.monitoring.logging import configure_logging, get_logger
from demand_forecast.monitoring.metrics import PrometheusMetrics

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,128}$")


def create_app(settings_override: Settings | None = None) -> FastAPI:
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(level=settings.log_level, json_logs=settings.log_json)
        settings.ensure_runtime_directories()
        metrics = PrometheusMetrics()
        repository = LocalModelArtifactRepository(settings.artifact_dir)
        service = ForecastService(
            repository,
            SystemClock(),
            metrics,
            default_interval_coverage=settings.default_interval_coverage,
            max_horizon_days=settings.max_forecast_horizon_days,
        )
        application.state.container = ServiceContainer(
            settings=settings,
            repository=repository,
            forecast_service=service,
            metrics=metrics,
            started_at=datetime.now(UTC),
        )
        get_logger(__name__).info("service_started", version=__version__)
        yield
        get_logger(__name__).info("service_stopped")

    application = FastAPI(
        title="Demand Forecast Engine",
        summary="Rental-property occupancy, demand, and revenue forecasting",
        version=__version__,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    if settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        )

    @application.middleware("http")
    async def request_context(
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        supplied_id = request.headers.get("X-Request-ID", "")
        request_id = supplied_id if REQUEST_ID_PATTERN.fullmatch(supplied_id) else uuid.uuid4().hex
        request.state.request_id = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        state_container = getattr(request.app.state, "container", None)
        container = state_container if isinstance(state_container, ServiceContainer) else None
        if container:
            container.metrics.http_in_progress.inc()
        try:
            response = await call_next(request)
        finally:
            duration = time.perf_counter() - started
            if container:
                container.metrics.http_in_progress.dec()
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched")
        if container:
            container.metrics.http_requests.labels(
                method=request.method,
                route=route_path,
                status_class=f"{response.status_code // 100}xx",
            ).inc()
            container.metrics.http_duration.labels(
                method=request.method,
                route=route_path,
            ).observe(duration)
        response.headers["X-Request-ID"] = request_id
        get_logger(__name__).info(
            "http_request_completed",
            method=request.method,
            route=route_path,
            status=response.status_code,
            duration_seconds=round(duration, 6),
        )
        structlog.contextvars.clear_contextvars()
        return response

    application.include_router(system_router)
    application.include_router(forecast_router)
    register_exception_handlers(application)
    return application


app = create_app()
