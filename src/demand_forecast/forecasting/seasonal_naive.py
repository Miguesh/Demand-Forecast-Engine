"""A dependable seasonal baseline with no third-party model dependency."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

from demand_forecast.application.dto import FutureRow, PointPrediction
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ForecastInputError
from demand_forecast.forecasting._shared import (
    bound_prediction,
    target_value,
    validate_future_rows,
    validate_observations,
)


class SeasonalNaiveModel:
    """Repeat the value from the same day in the previous seasonal cycle."""

    def __init__(self, season_length: int = 7) -> None:
        if season_length < 1:
            raise ValueError("season_length must be at least one")
        self.season_length = season_length
        self._property_id: str | None = None
        self._target: ForecastTarget | None = None
        self._history: dict[date, float] = {}
        self._training_end: date | None = None

    @property
    def name(self) -> str:
        return "seasonal_naive"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return ()

    def fit(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> SeasonalNaiveModel:
        ordered, property_id = validate_observations(observations)
        self._property_id = property_id
        self._target = target
        self._history = {item.date: target_value(item, target) for item in ordered}
        self._training_end = ordered[-1].date
        return self

    def predict(self, rows: Sequence[FutureRow]) -> tuple[PointPrediction, ...]:
        if self._property_id is None or self._target is None or self._training_end is None:
            raise ForecastInputError("seasonal naive model has not been fitted")
        ordered = validate_future_rows(
            rows,
            property_id=self._property_id,
            training_end=self._training_end,
        )
        history = dict(self._history)
        predictions: list[PointPrediction] = []
        for row in ordered:
            seasonal_date = row.date - timedelta(days=self.season_length)
            if seasonal_date in history:
                value = history[seasonal_date]
            else:
                available = [history[item] for item in sorted(history) if item < row.date]
                recent = available[-self.season_length :]
                if not recent:
                    raise ForecastInputError(
                        "no historical value is available for the forecast date"
                    )
                value = sum(recent) / len(recent)
            value = bound_prediction(value, self._target)
            history[row.date] = value
            predictions.append(PointPrediction(row.date, value))
        return tuple(predictions)
