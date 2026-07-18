"""Leakage-safe tabular features used by the global tree adapter."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from demand_forecast.application.dto import FutureRow
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget

type FeatureValue = str | float

CALENDAR_FEATURE_NAMES = (
    "weekday",
    "month",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
    "days_since_start",
)
LAG_FEATURE_NAMES = ("lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_mean_28")


@dataclass(frozen=True, slots=True)
class TabularFeatureSpec:
    """Stable classification of supplied features for preprocessing."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (*CALENDAR_FEATURE_NAMES, *self.numeric, *self.categorical, *LAG_FEATURE_NAMES)

    @property
    def numeric_model_features(self) -> tuple[str, ...]:
        return (*CALENDAR_FEATURE_NAMES, *self.numeric, *LAG_FEATURE_NAMES)


def infer_feature_spec(observations: Sequence[DailyObservation]) -> TabularFeatureSpec:
    """Classify a deterministic union of raw observation features."""

    names = sorted({name for observation in observations for name in observation.features})
    categorical: list[str] = []
    numeric: list[str] = []
    for name in names:
        non_null = [observation.features.get(name) for observation in observations]
        values = [value for value in non_null if value is not None]
        if any(isinstance(value, str) for value in values):
            categorical.append(name)
        else:
            numeric.append(name)
    return TabularFeatureSpec(tuple(numeric), tuple(categorical))


def calendar_features(value_date: date, *, series_start: date) -> dict[str, float]:
    """Return deterministic features known for every future date."""

    day_of_year = value_date.timetuple().tm_yday
    angle = 2.0 * math.pi * day_of_year / 365.25
    return {
        "weekday": float(value_date.weekday()),
        "month": float(value_date.month),
        "day_of_year_sin": math.sin(angle),
        "day_of_year_cos": math.cos(angle),
        "is_weekend": float(value_date.weekday() >= 5),
        "days_since_start": float((value_date - series_start).days),
    }


def _raw_features(
    values: Mapping[str, str | int | float | bool | None],
    spec: TabularFeatureSpec,
) -> dict[str, FeatureValue]:
    record: dict[str, FeatureValue] = {}
    for name in spec.numeric:
        value = values.get(name)
        if value is None or isinstance(value, str):
            record[name] = math.nan
        else:
            record[name] = float(value)
    for name in spec.categorical:
        value = values.get(name)
        record[name] = "__missing__" if value is None else str(value)
    return record


def _lag_features(value_date: date, history: Mapping[date, float]) -> dict[str, float]:
    ordered_values = [history[item] for item in sorted(history) if item < value_date]

    def lag(days: int) -> float:
        return float(history.get(value_date - timedelta(days=days), math.nan))

    def rolling(window: int) -> float:
        values = ordered_values[-window:]
        return sum(values) / len(values) if values else math.nan

    return {
        "lag_1": lag(1),
        "lag_7": lag(7),
        "lag_14": lag(14),
        "rolling_mean_7": rolling(7),
        "rolling_mean_28": rolling(28),
    }


def feature_record(
    row: FutureRow,
    *,
    spec: TabularFeatureSpec,
    history: Mapping[date, float],
    series_start: date,
) -> dict[str, FeatureValue]:
    """Build one future feature record using only prior target values."""

    return {
        **calendar_features(row.date, series_start=series_start),
        **_raw_features(row.features, spec),
        **_lag_features(row.date, history),
    }


def training_feature_rows(
    observations: Sequence[DailyObservation],
    target: ForecastTarget,
    spec: TabularFeatureSpec,
) -> tuple[tuple[dict[str, FeatureValue], ...], tuple[float, ...]]:
    """Build supervised rows, updating lag history only after each row is emitted."""

    if not observations:
        return (), ()
    ordered = sorted(observations, key=lambda item: item.date)
    series_start = ordered[0].date
    history: dict[date, float] = {}
    records: list[dict[str, FeatureValue]] = []
    targets: list[float] = []
    for observation in ordered:
        row = FutureRow(observation.property_id, observation.date, observation.features)
        records.append(feature_record(row, spec=spec, history=history, series_start=series_start))
        value = float(getattr(observation, target.value))
        targets.append(value)
        history[observation.date] = value
    return tuple(records), tuple(targets)
