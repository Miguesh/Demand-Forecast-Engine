from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.features.pipeline import FeaturePipeline


def _observation(
    day_offset: int,
    demand: float,
    *,
    property_id: str = "property-1",
) -> DailyObservation:
    return DailyObservation(
        property_id=property_id,
        date=date(2026, 1, 1) + timedelta(days=day_offset),
        occupancy=0,
        demand=demand,
        revenue=0,
        capacity_units=10,
        sellable_units=10,
        occupied_units=0,
    )


def test_lags_and_rolling_features_never_include_current_target() -> None:
    pipeline = FeaturePipeline(lags=(1,), rolling_windows=(2,))
    baseline = tuple(_observation(index, value) for index, value in enumerate((10, 20, 30, 40)))
    changed_current = tuple(
        _observation(index, value) for index, value in enumerate((10, 20, 999, 40))
    )

    baseline_frame = pipeline.transform_history(baseline, ForecastTarget.DEMAND)
    changed_frame = pipeline.transform_history(changed_current, ForecastTarget.DEMAND)

    third_baseline = baseline_frame.iloc[2]
    third_changed = changed_frame.iloc[2]
    assert third_baseline["target_lag_1"] == 20
    assert third_baseline["target_rolling_mean_2"] == 15
    assert third_changed["target_lag_1"] == third_baseline["target_lag_1"]
    assert third_changed["target_rolling_mean_2"] == third_baseline["target_rolling_mean_2"]

    assert baseline_frame.iloc[3]["target_lag_1"] == 30
    assert changed_frame.iloc[3]["target_lag_1"] == 999


def test_lags_do_not_cross_property_boundaries() -> None:
    pipeline = FeaturePipeline(lags=(1,), rolling_windows=(2,))
    observations = (
        _observation(0, 10, property_id="property-1"),
        _observation(0, 100, property_id="property-2"),
        _observation(1, 200, property_id="property-2"),
    )

    frame = pipeline.transform_history(observations, ForecastTarget.DEMAND)
    first_property_two_row = frame[frame["property_id"] == "property-2"].iloc[0]
    second_property_two_row = frame[frame["property_id"] == "property-2"].iloc[1]

    assert pd.isna(first_property_two_row["target_lag_1"])
    assert second_property_two_row["target_lag_1"] == 100
