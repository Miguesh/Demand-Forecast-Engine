from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from demand_forecast import __version__
from demand_forecast.api.dependencies import ContainerDependency, require_api_key
from demand_forecast.api.schemas import (
    HealthResponse,
    ModelsResponse,
    ModelSummaryResponse,
    VersionResponse,
)

router = APIRouter(tags=["system"])


@router.get("/health/live", response_model=HealthResponse)
def liveness(container: ContainerDependency) -> HealthResponse:
    return HealthResponse(status="ok", service=container.settings.service_name, version=__version__)


@router.get("/health/ready", response_model=HealthResponse)
def readiness(
    response: Response,
    container: ContainerDependency,
) -> HealthResponse:
    ready, reason = container.repository.readiness()
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="not_ready",
            service=container.settings.service_name,
            version=__version__,
            reason=reason,
        )
    return HealthResponse(
        status="ready", service=container.settings.service_name, version=__version__
    )


@router.get("/version", response_model=VersionResponse)
def version(container: ContainerDependency) -> VersionResponse:
    return VersionResponse(
        service=container.settings.service_name,
        version=__version__,
        environment=container.settings.environment,
    )


@router.get(
    "/api/v1/models/active",
    response_model=ModelsResponse,
    dependencies=[Depends(require_api_key)],
)
def active_models(container: ContainerDependency) -> ModelsResponse:
    models = [
        ModelSummaryResponse.from_dto(value)
        for value in container.repository.list_models()
        if value.is_champion
    ]
    return ModelsResponse(models=models)


@router.get("/metrics", include_in_schema=False)
def metrics(container: ContainerDependency) -> Response:
    return Response(content=container.metrics.render(), media_type="text/plain; version=0.0.4")
