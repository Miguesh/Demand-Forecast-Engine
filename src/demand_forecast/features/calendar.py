from __future__ import annotations

import math
from typing import Any

import holidays
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CalendarFeatureTransformer(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Add deterministic calendar features without learning from future rows."""

    def __init__(self, *, date_column: str = "date", country: str = "US") -> None:
        self.date_column = date_column
        self.country = country

    def fit(self, x: pd.DataFrame, y: Any = None) -> CalendarFeatureTransformer:
        del y
        if self.date_column not in x.columns:
            raise ValueError(f"missing date column {self.date_column!r}")
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        if self.date_column not in x.columns:
            raise ValueError(f"missing date column {self.date_column!r}")
        frame = x.copy()
        dates = pd.to_datetime(frame[self.date_column], errors="raise")
        frame[self.date_column] = dates.dt.date
        frame["day_of_week"] = dates.dt.dayofweek.astype("int16")
        frame["day_of_month"] = dates.dt.day.astype("int16")
        frame["day_of_year"] = dates.dt.dayofyear.astype("int16")
        frame["week_of_year"] = dates.dt.isocalendar().week.astype("int16")
        frame["month"] = dates.dt.month.astype("int16")
        frame["quarter"] = dates.dt.quarter.astype("int16")
        frame["is_weekend"] = (dates.dt.dayofweek >= 5).astype("int8")
        frame["year_sin"] = (2 * math.pi * dates.dt.dayofyear / 365.25).map(math.sin)
        frame["year_cos"] = (2 * math.pi * dates.dt.dayofyear / 365.25).map(math.cos)
        frame["week_sin"] = (2 * math.pi * dates.dt.dayofweek / 7).map(math.sin)
        frame["week_cos"] = (2 * math.pi * dates.dt.dayofweek / 7).map(math.cos)
        frame["trend_days"] = (dates - pd.Timestamp("2000-01-01")).dt.days
        holiday_calendar = holidays.country_holidays(
            self.country,
            years=sorted(set(dates.dt.year.tolist())),
        )
        frame["is_holiday"] = dates.dt.date.map(lambda value: int(value in holiday_calendar))
        return frame
