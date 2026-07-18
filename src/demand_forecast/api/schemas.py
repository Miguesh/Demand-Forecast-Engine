from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from demand_forecast.application.dto import ModelSummary
from demand_forecast.domain.entities import Forecast
from demand_forecast.domain.enums import ForecastTarget


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


FeatureValue = str | int | float | bool | None


class FutureFeatureRow(ApiModel):
    date: date
    features: dict[str, FeatureValue] = Field(default_factory=dict)


class ForecastRequest(ApiModel):
    property_id: str = Field(min_length=1, max_length=200)
    forecast_start: date
    horizon_days: int = Field(default=30, ge=1, le=1095)
    targets: list[ForecastTarget] = Field(
        default_factory=lambda: list(ForecastTarget), min_length=1, max_length=3
    )
    as_of: datetime | None = None
    interval_coverage: float | None = Field(default=None, gt=0.5, lt=1)
    model_versions: dict[ForecastTarget, str] = Field(default_factory=dict)
    future_features: list[FutureFeatureRow] = Field(default_factory=list)

    @field_validator("as_of")
    @classmethod
    def as_of_must_be_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("as_of must include a UTC offset")
        return value

    @model_validator(mode="after")
    def validate_unique_values(self) -> ForecastRequest:
        if len(self.targets) != len(set(self.targets)):
            raise ValueError("targets cannot contain duplicates")
        dates = [item.date for item in self.future_features]
        if len(dates) != len(set(dates)):
            raise ValueError("future_features cannot contain duplicate dates")
        end = self.forecast_start.fromordinal(
            self.forecast_start.toordinal() + self.horizon_days - 1
        )
        invalid = [value for value in dates if value < self.forecast_start or value > end]
        if invalid:
            raise ValueError("future feature dates must fall inside the forecast horizon")
        return self


class ForecastPointResponse(ApiModel):
    date: date
    value: float
    lower: float
    upper: float
    confidence: Annotated[float, Field(ge=0, le=1)]
    confidence_components: dict[str, float]


class TargetForecastResponse(ApiModel):
    target: ForecastTarget
    unit: str
    currency: str | None = None
    model_name: str
    model_version: str
    interval_coverage: float
    points: list[ForecastPointResponse]
    metadata: dict[str, Any]

    @classmethod
    def from_domain(cls, forecast: Forecast) -> TargetForecastResponse:
        units = {
            ForecastTarget.OCCUPANCY: "ratio",
            ForecastTarget.DEMAND: "unit_nights",
            ForecastTarget.REVENUE: "property_currency",
        }
        return cls(
            target=forecast.target,
            unit=units[forecast.target],
            currency=(
                str(forecast.metadata["currency"])
                if forecast.target is ForecastTarget.REVENUE
                and forecast.metadata.get("currency") is not None
                else None
            ),
            model_name=forecast.model_name,
            model_version=forecast.model_version,
            interval_coverage=forecast.interval_coverage,
            points=[
                ForecastPointResponse(
                    date=item.date,
                    value=item.value,
                    lower=item.lower,
                    upper=item.upper,
                    confidence=item.confidence,
                    confidence_components=dict(item.confidence_components),
                )
                for item in forecast.points
            ],
            metadata=dict(forecast.metadata),
        )


class ForecastResponse(ApiModel):
    property_id: str
    forecast_start: date
    horizon_days: int
    as_of: datetime
    forecasts: list[TargetForecastResponse]
    warnings: list[str] = Field(default_factory=list)


class BatchForecastRequest(ApiModel):
    requests: list[ForecastRequest] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def enforce_point_limit(self) -> BatchForecastRequest:
        points = sum(len(item.targets) * item.horizon_days for item in self.requests)
        if points > 10_000:
            raise ValueError("batch cannot request more than 10,000 target-date points")
        return self


class BatchItemResponse(ApiModel):
    index: int
    status: Literal["success", "error"]
    result: ForecastResponse | None = None
    error: dict[str, Any] | None = None


class BatchForecastResponse(ApiModel):
    items: list[BatchItemResponse]


class ModelSummaryResponse(ApiModel):
    property_id: str
    target: ForecastTarget
    model_name: str
    model_version: str
    trained_at: datetime
    is_champion: bool
    metrics: dict[str, float]

    @classmethod
    def from_dto(cls, value: ModelSummary) -> ModelSummaryResponse:
        return cls(
            property_id=value.property_id,
            target=value.target,
            model_name=value.model_name,
            model_version=value.model_version,
            trained_at=value.trained_at,
            is_champion=value.is_champion,
            metrics=dict(value.metrics),
        )


class ModelsResponse(ApiModel):
    models: list[ModelSummaryResponse]


class HealthResponse(ApiModel):
    status: Literal["ok", "ready", "not_ready", "degraded"]
    service: str
    version: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reason: str | None = None


class VersionResponse(ApiModel):
    service: str
    version: str
    environment: str


class ProblemDetails(ApiModel):
    type: str = "about:blank"
    title: str
    status: int
    detail: str
    instance: str
    code: str
    request_id: str
    errors: list[dict[str, Any]] = Field(default_factory=list)
