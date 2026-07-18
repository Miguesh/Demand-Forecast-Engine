from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from datetime import date, timedelta

from demand_forecast.application.dto import FutureRow
from demand_forecast.application.ports import Clock, MetricsSink, ModelArtifactRepository
from demand_forecast.domain.entities import Forecast, ForecastPoint
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ForecastInputError


def conformal_radius(residuals: Sequence[float], coverage: float) -> float:
    if not 0.5 < coverage < 1:
        raise ForecastInputError("interval coverage must be between 0.5 and 1")
    clean = sorted(abs(float(value)) for value in residuals if math.isfinite(float(value)))
    if not clean:
        return 0.0
    rank = min(len(clean) - 1, max(0, math.ceil((len(clean) + 1) * coverage) - 1))
    return clean[rank]


class ForecastService:
    def __init__(
        self,
        repository: ModelArtifactRepository,
        clock: Clock,
        metrics: MetricsSink,
        *,
        default_interval_coverage: float = 0.9,
        max_horizon_days: int = 365,
    ) -> None:
        self.repository = repository
        self.clock = clock
        self.metrics = metrics
        self.default_interval_coverage = default_interval_coverage
        self.max_horizon_days = max_horizon_days

    def forecast(
        self,
        *,
        property_id: str,
        target: ForecastTarget,
        start_date: date,
        horizon_days: int,
        future_features: Mapping[date, Mapping[str, str | int | float | bool | None]] | None = None,
        interval_coverage: float | None = None,
        model_version: str | None = None,
    ) -> Forecast:
        if not property_id.strip():
            raise ForecastInputError("property_id cannot be blank")
        if not 1 <= horizon_days <= self.max_horizon_days:
            raise ForecastInputError(f"horizon_days must be between 1 and {self.max_horizon_days}")
        coverage = (
            self.default_interval_coverage if interval_coverage is None else interval_coverage
        )
        if not 0.5 < coverage < 1:
            raise ForecastInputError("interval coverage must be between 0.5 and 1")

        model, metadata, residuals = self.repository.load(property_id, target, model_version)
        feature_values = future_features or {}
        rows = tuple(
            FutureRow(
                property_id=property_id,
                date=start_date + timedelta(days=offset),
                features=feature_values.get(start_date + timedelta(days=offset), {}),
            )
            for offset in range(horizon_days)
        )
        started = time.perf_counter()
        raw_predictions = model.predict(rows)
        duration = time.perf_counter() - started
        if len(raw_predictions) != horizon_days:
            raise ForecastInputError(
                f"model returned {len(raw_predictions)} points for a {horizon_days}-day request"
            )
        if tuple(item.date for item in raw_predictions) != tuple(item.date for item in rows):
            raise ForecastInputError("model prediction dates do not match requested dates")

        radius = conformal_radius(residuals, coverage)
        empirical_coverage = metadata.metrics.get(
            "interval_coverage", coverage if residuals else 0.0
        )
        coverage_component = max(0.0, 1.0 - abs(empirical_coverage - coverage) / coverage)
        data_component = min(1.0, metadata.training_rows / 365)
        calibration_component = min(1.0, len(residuals) / 50)
        scale = max(
            abs(metadata.metrics.get("actual_mean", 0.0)),
            abs(metadata.metrics.get("mae", 0.0)),
            1e-6,
        )
        sharpness_component = 1.0 / (1.0 + radius / scale)

        points: list[ForecastPoint] = []
        for index, prediction in enumerate(raw_predictions, start=1):
            value = self._bound(prediction.value, target)
            lower = self._bound(value - radius, target)
            upper = self._bound(value + radius, target)
            lower = min(lower, value)
            upper = max(upper, value)
            horizon_component = math.exp(-index / 180)
            confidence = (
                0.25 * coverage_component
                + 0.25 * data_component
                + 0.2 * calibration_component
                + 0.2 * sharpness_component
                + 0.1 * horizon_component
            )
            points.append(
                ForecastPoint(
                    date=prediction.date,
                    value=value,
                    lower=lower,
                    upper=upper,
                    confidence=max(0.0, min(1.0, confidence)),
                    confidence_components={
                        "calibration_coverage": coverage_component,
                        "calibration_sample": calibration_component,
                        "data_sufficiency": data_component,
                        "interval_sharpness": sharpness_component,
                        "horizon": horizon_component,
                    },
                )
            )
        self.metrics.record_forecast(metadata.model_name, target.value, horizon_days, duration)
        return Forecast(
            property_id=property_id,
            target=target,
            model_name=metadata.model_name,
            model_version=metadata.model_version,
            generated_at=self.clock.now(),
            interval_coverage=coverage,
            points=tuple(points),
            metadata={
                "training_start": metadata.training_start.isoformat(),
                "training_end": metadata.training_end.isoformat(),
                "training_rows": metadata.training_rows,
                "data_fingerprint": metadata.data_fingerprint,
                "demand_is_proxy": metadata.demand_is_proxy,
                "currency": metadata.currency,
                "confidence_semantics": "operational_reliability_score_not_probability",
            },
        )

    @staticmethod
    def _bound(value: float, target: ForecastTarget) -> float:
        if not math.isfinite(value):
            raise ForecastInputError("model returned a non-finite prediction")
        if target is ForecastTarget.OCCUPANCY:
            return min(1.0, max(0.0, float(value)))
        return max(0.0, float(value))
