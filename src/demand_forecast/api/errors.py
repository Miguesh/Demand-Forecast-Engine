from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from demand_forecast.api.schemas import ProblemDetails
from demand_forecast.domain.errors import (
    DataValidationError,
    ForecastInputError,
    ModelNotFoundError,
    ModelTrainingError,
)


def _response(
    request: Request,
    *,
    status: int,
    title: str,
    detail: str,
    code: str,
    errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    problem = ProblemDetails(
        title=title,
        status=status,
        detail=detail,
        instance=request.url.path,
        code=code,
        request_id=getattr(request.state, "request_id", "unknown"),
        errors=errors or [],
    )
    return JSONResponse(
        status_code=status,
        content=problem.model_dump(mode="json"),
        media_type="application/problem+json",
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(item) for item in error["loc"]),
                "message": error["msg"],
                "type": error["type"],
            }
            for error in exc.errors()
        ]
        return _response(
            request,
            status=422,
            title="Request validation failed",
            detail="One or more request fields are invalid.",
            code="request_validation_error",
            errors=errors,
        )

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(request: Request, exc: ModelNotFoundError) -> JSONResponse:
        return _response(
            request,
            status=503,
            title="Model unavailable",
            detail=str(exc),
            code="model_unavailable",
        )

    @app.exception_handler(ForecastInputError)
    async def forecast_input_handler(request: Request, exc: ForecastInputError) -> JSONResponse:
        return _response(
            request,
            status=422,
            title="Forecast input is invalid",
            detail=str(exc),
            code="forecast_input_error",
        )

    @app.exception_handler(DataValidationError)
    async def data_validation_handler(request: Request, exc: DataValidationError) -> JSONResponse:
        return _response(
            request,
            status=422,
            title="Data validation failed",
            detail=str(exc),
            code="data_validation_error",
            errors=exc.errors,
        )

    @app.exception_handler(ModelTrainingError)
    async def model_training_handler(request: Request, exc: ModelTrainingError) -> JSONResponse:
        return _response(
            request,
            status=500,
            title="Model training failed",
            detail=str(exc),
            code="model_training_error",
        )
