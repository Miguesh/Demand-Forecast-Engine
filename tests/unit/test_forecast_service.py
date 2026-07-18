from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import pytest

from demand_forecast.application.dto import FutureRow, ModelMetadata, PointPrediction
from demand_forecast.application.services.forecast import ForecastService
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ForecastInputError, ModelNotFoundError
from demand_forecast.forecasting.seasonal_naive import SeasonalNaiveModel


class _Clock:
    instant = datetime(2026, 2, 1, 12, tzinfo=UTC)

    def now(self) -> datetime:
        return self.instant


class _Metrics:
    def __init__(self) -> None:
        self.forecasts: list[tuple[str, str, int, float]] = []

    def record_forecast(
        self,
        model_name: str,
        target: str,
        horizon: int,
        duration_seconds: float,
    ) -> None:
        self.forecasts.append((model_name, target, horizon, duration_seconds))

    def record_training(
        self,
        model_name: str,
        target: str,
        status: str,
        duration_seconds: float,
    ) -> None:
        del model_name, target, status, duration_seconds

    def record_data_quality(self, check: str, failures: int) -> None:
        del check, failures


class _Repository:
    def __init__(
        self,
        model: object,
        metadata: ModelMetadata,
        residuals: tuple[float, ...] = (),
    ) -> None:
        self.model = model
        self.metadata = metadata
        self.residuals = residuals

    def load(
        self,
        property_id: str,
        target: ForecastTarget,
        version: str | None = None,
    ) -> tuple[object, ModelMetadata, tuple[float, ...]]:
        del version
        if property_id != self.metadata.property_id or target is not self.metadata.target:
            raise ModelNotFoundError("model not found")
        return self.model, self.metadata, self.residuals


class _BrokenModel:
    name = "broken"
    feature_names: tuple[str, ...] = ()

    def __init__(self, values: Sequence[float], *, shift_dates: bool = False) -> None:
        self.values = values
        self.shift_dates = shift_dates

    def predict(self, rows: Sequence[FutureRow]) -> tuple[PointPrediction, ...]:
        return tuple(
            PointPrediction(
                row.date + timedelta(days=int(self.shift_dates)),
                value,
            )
            for row, value in zip(rows, self.values, strict=False)
        )


def _observations() -> tuple[DailyObservation, ...]:
    start = date(2026, 1, 1)
    return tuple(
        DailyObservation(
            property_id="property-1",
            date=start + timedelta(days=index),
            occupancy=0.95,
            demand=5,
            revenue=500,
            capacity_units=20,
            sellable_units=20,
            occupied_units=19,
        )
        for index in range(14)
    )


def _metadata(target: ForecastTarget = ForecastTarget.OCCUPANCY) -> ModelMetadata:
    observations = _observations()
    return ModelMetadata(
        property_id="property-1",
        target=target,
        model_name="seasonal_naive",
        model_version="v1",
        trained_at=datetime(2026, 2, 1, tzinfo=UTC),
        training_rows=365,
        training_start=observations[0].date,
        training_end=observations[-1].date,
        interval_coverage=0.9,
        metrics={"mae": 0.1, "actual_mean": 0.5, "interval_coverage": 0.9},
        data_fingerprint="fingerprint",
    )


def test_service_bounds_intervals_reports_confidence_and_records_metrics() -> None:
    observations = _observations()
    model = SeasonalNaiveModel().fit(observations, ForecastTarget.OCCUPANCY)
    metrics = _Metrics()
    service = ForecastService(
        _Repository(model, _metadata(), (0.2,) * 50),  # type: ignore[arg-type]
        _Clock(),
        metrics,
    )

    result = service.forecast(
        property_id="property-1",
        target=ForecastTarget.OCCUPANCY,
        start_date=observations[-1].date + timedelta(days=1),
        horizon_days=3,
    )

    assert result.generated_at == _Clock.instant
    assert len(result.points) == 3
    assert all(0 <= point.lower <= point.value <= point.upper <= 1 for point in result.points)
    assert result.points[0].lower == pytest.approx(0.75)
    assert result.points[0].upper == 1
    assert all(0 <= point.confidence <= 1 for point in result.points)
    assert set(result.points[0].confidence_components) == {
        "calibration_coverage",
        "calibration_sample",
        "data_sufficiency",
        "interval_sharpness",
        "horizon",
    }
    assert result.points[0].confidence > result.points[-1].confidence
    assert result.metadata["confidence_semantics"] == (
        "operational_reliability_score_not_probability"
    )
    assert len(metrics.forecasts) == 1
    assert metrics.forecasts[0][:3] == ("seasonal_naive", "occupancy", 3)
    assert metrics.forecasts[0][3] >= 0


@pytest.mark.parametrize(
    ("property_id", "horizon", "coverage", "message"),
    [
        (" ", 1, None, "property_id cannot be blank"),
        ("property-1", 0, None, "horizon_days must be between"),
        ("property-1", 366, None, "horizon_days must be between"),
        ("property-1", 1, 0.5, "interval coverage must be between"),
        ("property-1", 1, 0.0, "interval coverage must be between"),
    ],
)
def test_service_rejects_invalid_requests(
    property_id: str,
    horizon: int,
    coverage: float | None,
    message: str,
) -> None:
    model = SeasonalNaiveModel().fit(_observations(), ForecastTarget.OCCUPANCY)
    service = ForecastService(
        _Repository(model, _metadata()),  # type: ignore[arg-type]
        _Clock(),
        _Metrics(),
    )

    with pytest.raises(ForecastInputError, match=message):
        service.forecast(
            property_id=property_id,
            target=ForecastTarget.OCCUPANCY,
            start_date=date(2026, 1, 15),
            horizon_days=horizon,
            interval_coverage=coverage,
        )


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (_BrokenModel((0.5,)), "model returned 1 points"),
        (_BrokenModel((0.5, 0.5), shift_dates=True), "prediction dates do not match"),
        (_BrokenModel((float("nan"), float("nan"))), "non-finite prediction"),
    ],
)
def test_service_rejects_malformed_model_output(model: _BrokenModel, message: str) -> None:
    service = ForecastService(
        _Repository(model, _metadata()),  # type: ignore[arg-type]
        _Clock(),
        _Metrics(),
    )

    with pytest.raises(ForecastInputError, match=message):
        service.forecast(
            property_id="property-1",
            target=ForecastTarget.OCCUPANCY,
            start_date=date(2026, 1, 15),
            horizon_days=2,
        )


def test_service_propagates_missing_model_failure() -> None:
    model = SeasonalNaiveModel().fit(_observations(), ForecastTarget.OCCUPANCY)
    service = ForecastService(
        _Repository(model, _metadata()),  # type: ignore[arg-type]
        _Clock(),
        _Metrics(),
    )

    with pytest.raises(ModelNotFoundError, match="model not found"):
        service.forecast(
            property_id="missing-property",
            target=ForecastTarget.OCCUPANCY,
            start_date=date(2026, 1, 15),
            horizon_days=1,
        )
