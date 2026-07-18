"""Small dependency-free helpers shared by model adapters."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date

from demand_forecast.application.dto import FutureRow
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ForecastInputError, ModelTrainingError


def target_value(observation: DailyObservation, target: ForecastTarget) -> float:
    """Return the canonical target value for an observation."""

    return float(getattr(observation, target.value))


def transform_target(value: float, target: ForecastTarget) -> float:
    """Stabilize skewed non-negative targets while leaving occupancy interpretable."""

    if target is ForecastTarget.OCCUPANCY:
        return value
    return math.log1p(max(0.0, value))


def inverse_target(value: float, target: ForecastTarget) -> float:
    """Undo ``transform_target`` and enforce target-domain bounds."""

    if target is ForecastTarget.OCCUPANCY:
        return min(1.0, max(0.0, value))
    # Guard against overflow from a malformed or badly extrapolated estimator.
    return max(0.0, math.expm1(min(value, 700.0)))


def bound_prediction(value: float, target: ForecastTarget) -> float:
    """Apply physical bounds to a prediction already on the original scale."""

    if not math.isfinite(value):
        raise ForecastInputError("model produced a non-finite prediction")
    if target is ForecastTarget.OCCUPANCY:
        return min(1.0, max(0.0, value))
    return max(0.0, value)


def validate_observations(
    observations: Sequence[DailyObservation],
    *,
    minimum_rows: int = 1,
) -> tuple[tuple[DailyObservation, ...], str]:
    """Validate and sort a single-property daily training series."""

    if len(observations) < minimum_rows:
        raise ModelTrainingError(
            f"at least {minimum_rows} daily observations are required; got {len(observations)}"
        )
    property_ids = {item.property_id for item in observations}
    if len(property_ids) != 1:
        raise ModelTrainingError("a fitted model must contain exactly one property")
    ordered = tuple(sorted(observations, key=lambda item: item.date))
    dates = [item.date for item in ordered]
    if len(set(dates)) != len(dates):
        raise ModelTrainingError("training observations contain duplicate dates")
    return ordered, next(iter(property_ids))


def validate_future_rows(
    rows: Sequence[FutureRow],
    *,
    property_id: str,
    training_end: date | None = None,
    contiguous: bool = False,
) -> tuple[FutureRow, ...]:
    """Validate and sort future rows for a fitted single-property model."""

    if not rows:
        return ()
    if any(row.property_id != property_id for row in rows):
        raise ForecastInputError("forecast rows do not match the fitted property")
    ordered = tuple(sorted(rows, key=lambda row: row.date))
    dates = [row.date for row in ordered]
    if len(set(dates)) != len(dates):
        raise ForecastInputError("forecast rows contain duplicate dates")
    if training_end is not None and dates[0] <= training_end:
        raise ForecastInputError("forecast dates must be after the end of training data")
    if contiguous:
        expected_ordinal = dates[0].toordinal()
        for row in ordered:
            if row.date.toordinal() != expected_ordinal:
                raise ForecastInputError("recursive forecasts require a contiguous daily horizon")
            expected_ordinal += 1
    return ordered
