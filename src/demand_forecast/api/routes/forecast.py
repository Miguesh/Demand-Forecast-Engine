from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from demand_forecast.api.container import ServiceContainer
from demand_forecast.api.dependencies import ContainerDependency, require_api_key
from demand_forecast.api.schemas import (
    BatchForecastRequest,
    BatchForecastResponse,
    BatchItemResponse,
    ForecastRequest,
    ForecastResponse,
    TargetForecastResponse,
)
from demand_forecast.domain.errors import DemandForecastError

router = APIRouter(prefix="/api/v1", tags=["forecasting"], dependencies=[Depends(require_api_key)])


def _execute(request: ForecastRequest, container: ServiceContainer) -> ForecastResponse:
    if request.horizon_days > container.settings.max_forecast_horizon_days:
        from demand_forecast.domain.errors import ForecastInputError

        raise ForecastInputError(
            f"horizon_days exceeds configured maximum of "
            f"{container.settings.max_forecast_horizon_days}"
        )
    features = {item.date: item.features for item in request.future_features}
    forecasts = [
        container.forecast_service.forecast(
            property_id=request.property_id,
            target=target,
            start_date=request.forecast_start,
            horizon_days=request.horizon_days,
            future_features=features,
            interval_coverage=request.interval_coverage,
            model_version=request.model_versions.get(target),
        )
        for target in request.targets
    ]
    warnings = []
    if any(
        bool(value.metadata.get("demand_is_proxy"))
        for value in forecasts
        if value.target.value == "demand"
    ):
        warnings.append("Demand is a reservation-based proxy, not unconstrained demand.")
    return ForecastResponse(
        property_id=request.property_id,
        forecast_start=request.forecast_start,
        horizon_days=request.horizon_days,
        as_of=request.as_of or datetime.now(UTC),
        forecasts=[TargetForecastResponse.from_domain(value) for value in forecasts],
        warnings=warnings,
    )


@router.post("/forecasts", response_model=ForecastResponse)
async def create_forecast(
    payload: ForecastRequest,
    container: ContainerDependency,
) -> ForecastResponse:
    return await run_in_threadpool(_execute, payload, container)


@router.post("/forecasts/batch", response_model=BatchForecastResponse)
async def create_batch_forecast(
    payload: BatchForecastRequest,
    container: ContainerDependency,
) -> BatchForecastResponse:
    items: list[BatchItemResponse] = []
    for index, request in enumerate(payload.requests):
        try:
            result = await run_in_threadpool(_execute, request, container)
            items.append(BatchItemResponse(index=index, status="success", result=result))
        except DemandForecastError as exc:
            items.append(
                BatchItemResponse(
                    index=index,
                    status="error",
                    error={"code": type(exc).__name__, "detail": str(exc)},
                )
            )
    return BatchForecastResponse(items=items)
