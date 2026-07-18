"""Lazy Prophet adapter implementing the application forecasting protocol."""

from __future__ import annotations

import math
from collections.abc import Sequence
from importlib import import_module
from typing import Any, cast

from demand_forecast.application.dto import FutureRow, PointPrediction
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ForecastInputError
from demand_forecast.forecasting._shared import (
    bound_prediction,
    inverse_target,
    target_value,
    transform_target,
    validate_future_rows,
    validate_observations,
)
from demand_forecast.forecasting.errors import OptionalDependencyError


class ProphetForecastModel:
    """A local Prophet model for one property and one forecast target."""

    def __init__(
        self,
        *,
        interval_coverage: float = 0.9,
        minimum_rows: int = 14,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not 0.5 < interval_coverage < 1.0:
            raise ValueError("interval_coverage must be between 0.5 and 1")
        self.interval_coverage = interval_coverage
        self.minimum_rows = minimum_rows
        self.model_kwargs = dict(model_kwargs or {})
        self._model: Any | None = None
        self._property_id: str | None = None
        self._target: ForecastTarget | None = None
        self._training_end: Any | None = None
        self._regressors: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return "prophet"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._regressors

    @staticmethod
    def _load_prophet() -> type[Any]:
        try:
            module = import_module("prophet")
        except ImportError as exc:
            raise OptionalDependencyError("prophet", extra="prophet") from exc
        return cast(type[Any], module.Prophet)

    @staticmethod
    def _finite_float(value: object) -> float:
        if not isinstance(value, (int, float)):
            raise ValueError("value is not numeric")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError("value is not finite")
        return converted

    @staticmethod
    def _eligible_regressors(observations: Sequence[DailyObservation]) -> tuple[str, ...]:
        names = sorted({name for item in observations for name in item.features})
        eligible: list[str] = []
        for name in names:
            values = [item.features.get(name) for item in observations]
            try:
                converted = [ProphetForecastModel._finite_float(value) for value in values]
            except ValueError:
                continue
            if len(set(converted)) > 1:
                eligible.append(name)
        return tuple(eligible)

    def fit(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> ProphetForecastModel:
        ordered, property_id = validate_observations(
            observations,
            minimum_rows=self.minimum_rows,
        )
        prophet_class = self._load_prophet()
        pandas = import_module("pandas")
        regressors = self._eligible_regressors(ordered)
        data: dict[str, list[Any]] = {
            "ds": [item.date for item in ordered],
            "y": [transform_target(target_value(item, target), target) for item in ordered],
        }
        for name in regressors:
            data[name] = [self._finite_float(item.features[name]) for item in ordered]
        if target is ForecastTarget.OCCUPANCY:
            data["floor"] = [0.0] * len(ordered)
            data["cap"] = [1.0] * len(ordered)

        kwargs: dict[str, Any] = {
            "daily_seasonality": False,
            "weekly_seasonality": True,
            "yearly_seasonality": "auto",
            "interval_width": self.interval_coverage,
            "growth": "logistic" if target is ForecastTarget.OCCUPANCY else "linear",
        }
        kwargs.update(self.model_kwargs)
        model = prophet_class(**kwargs)
        for name in regressors:
            model.add_regressor(name)
        model.fit(pandas.DataFrame(data))

        self._model = model
        self._property_id = property_id
        self._target = target
        self._training_end = ordered[-1].date
        self._regressors = regressors
        return self

    def predict(self, rows: Sequence[FutureRow]) -> tuple[PointPrediction, ...]:
        if (
            self._model is None
            or self._property_id is None
            or self._target is None
            or self._training_end is None
        ):
            raise ForecastInputError("Prophet model has not been fitted")
        ordered = validate_future_rows(
            rows,
            property_id=self._property_id,
            training_end=self._training_end,
        )
        if not ordered:
            return ()
        pandas = import_module("pandas")
        data: dict[str, list[Any]] = {"ds": [row.date for row in ordered]}
        for name in self._regressors:
            values = [row.features.get(name) for row in ordered]
            try:
                converted = [self._finite_float(value) for value in values]
            except ValueError:
                raise ForecastInputError(
                    f"future feature {name!r} is required and must be numeric"
                ) from None
            data[name] = converted
        if self._target is ForecastTarget.OCCUPANCY:
            data["floor"] = [0.0] * len(ordered)
            data["cap"] = [1.0] * len(ordered)
        forecast = self._model.predict(pandas.DataFrame(data))
        points: list[PointPrediction] = []
        for row, raw_value in zip(ordered, forecast["yhat"], strict=True):
            value = inverse_target(float(raw_value), self._target)
            points.append(PointPrediction(row.date, bound_prediction(value, self._target)))
        return tuple(points)
