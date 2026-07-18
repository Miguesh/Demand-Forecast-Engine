from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from demand_forecast.application.dto import FutureRow
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.features.calendar import CalendarFeatureTransformer
from demand_forecast.features.contracts import DEFAULT_FEATURE_CONTRACT, FeatureContract


def observations_to_frame(observations: Sequence[DailyObservation]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for item in observations:
        row: dict[str, object] = {
            "property_id": item.property_id,
            "date": item.date,
            "occupancy": item.occupancy,
            "demand": item.demand,
            "revenue": item.revenue,
            "capacity_units": item.capacity_units,
            "sellable_units": item.sellable_units,
            "occupied_units": item.occupied_units,
            "demand_is_proxy": item.demand_is_proxy,
        }
        row.update(item.features)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["property_id", "date"], ignore_index=True)


def future_rows_to_frame(rows: Sequence[FutureRow]) -> pd.DataFrame:
    values: list[dict[str, object]] = []
    for item in rows:
        value: dict[str, object] = {"property_id": item.property_id, "date": item.date}
        value.update(item.features)
        values.append(value)
    if not values:
        return pd.DataFrame()
    return pd.DataFrame(values).sort_values(["property_id", "date"], ignore_index=True)


class FeaturePipeline:
    def __init__(
        self,
        *,
        country: str = "US",
        lags: tuple[int, ...] = (1, 7, 14, 28),
        rolling_windows: tuple[int, ...] = (7, 28),
        contract: FeatureContract = DEFAULT_FEATURE_CONTRACT,
    ) -> None:
        if any(value < 1 for value in (*lags, *rolling_windows)):
            raise ValueError("lag and rolling windows must be positive")
        self.calendar = CalendarFeatureTransformer(country=country)
        self.lags = tuple(sorted(set(lags)))
        self.rolling_windows = tuple(sorted(set(rolling_windows)))
        self.contract = contract

    def transform_history(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> pd.DataFrame:
        frame = observations_to_frame(observations)
        if frame.empty:
            return frame
        self.calendar.fit(frame)
        frame = self.calendar.transform(frame)
        target_name = target.value
        groups = frame.groupby("property_id", sort=False)[target_name]
        for lag in self.lags:
            frame[f"target_lag_{lag}"] = groups.shift(lag)
        shifted = groups.shift(1)
        for window in self.rolling_windows:
            frame[f"target_rolling_mean_{window}"] = (
                shifted.groupby(frame["property_id"], sort=False)
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            frame[f"target_rolling_std_{window}"] = (
                shifted.groupby(frame["property_id"], sort=False)
                .rolling(window=window, min_periods=2)
                .std()
                .reset_index(level=0, drop=True)
            )
        return frame

    def transform_future(self, rows: Sequence[FutureRow]) -> pd.DataFrame:
        frame = future_rows_to_frame(rows)
        if frame.empty:
            return frame
        self.calendar.fit(frame)
        return self.calendar.transform(frame)
