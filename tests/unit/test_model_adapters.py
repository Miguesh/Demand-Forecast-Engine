from __future__ import annotations

import importlib
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from demand_forecast.application.dto import FutureRow
from demand_forecast.application.ports import ForecastModel
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ForecastInputError
from demand_forecast.forecasting import prophet_model, xgboost_model
from demand_forecast.forecasting.errors import OptionalDependencyError
from demand_forecast.forecasting.features import infer_feature_spec, training_feature_rows
from demand_forecast.forecasting.seasonal_naive import SeasonalNaiveModel
from demand_forecast.forecasting.tracking import LazyMlflowTracker, NoOpExperimentTracker


def _observation(
    day: date,
    *,
    demand: float,
    property_id: str = "property-1",
    feature: float = 1.0,
) -> DailyObservation:
    return DailyObservation(
        property_id=property_id,
        date=day,
        occupancy=0.5,
        demand=demand,
        revenue=demand * 100.0,
        capacity_units=2,
        sellable_units=2,
        occupied_units=1,
        features={"event_intensity": feature, "market": "coastal"},
    )


def _weekly_series(length: int = 21) -> tuple[DailyObservation, ...]:
    start = date(2025, 1, 1)
    return tuple(
        _observation(start + timedelta(days=index), demand=float(index % 7 + 1))
        for index in range(length)
    )


def test_seasonal_naive_conforms_to_application_protocol() -> None:
    assert isinstance(SeasonalNaiveModel(), ForecastModel)


def test_seasonal_naive_repeats_last_week_recursively() -> None:
    observations = _weekly_series()
    model = SeasonalNaiveModel().fit(observations, ForecastTarget.DEMAND)
    rows = tuple(
        FutureRow("property-1", observations[-1].date + timedelta(days=index))
        for index in range(1, 11)
    )

    predictions = model.predict(rows)

    assert [point.value for point in predictions] == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        1.0,
        2.0,
        3.0,
    ]


def test_seasonal_naive_rejects_another_property() -> None:
    observations = _weekly_series()
    model = SeasonalNaiveModel().fit(observations, ForecastTarget.DEMAND)

    with pytest.raises(ForecastInputError, match="fitted property"):
        model.predict((FutureRow("property-2", observations[-1].date + timedelta(days=1)),))


def test_training_features_never_use_current_or_future_target() -> None:
    observations = _weekly_series(16)
    altered = (*observations[:-1], _observation(observations[-1].date, demand=10_000.0))
    spec = infer_feature_spec(observations)

    rows, _ = training_feature_rows(observations, ForecastTarget.DEMAND, spec)
    altered_rows, _ = training_feature_rows(altered, ForecastTarget.DEMAND, spec)

    assert rows == altered_rows
    assert rows[7]["lag_7"] == 1.0
    assert rows[7]["rolling_mean_7"] == 4.0


def test_prophet_dependency_is_loaded_only_during_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def import_without_prophet(name: str):
        if name == "prophet":
            raise ModuleNotFoundError(name)
        return real_import(name)

    monkeypatch.setattr(prophet_model, "import_module", import_without_prophet)
    model = prophet_model.ProphetForecastModel()

    with pytest.raises(OptionalDependencyError, match="prophet"):
        model.fit(_weekly_series(), ForecastTarget.DEMAND)


def test_xgboost_dependency_is_loaded_only_during_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def import_without_xgboost(name: str):
        if name == "xgboost":
            raise ModuleNotFoundError(name)
        return real_import(name)

    monkeypatch.setattr(xgboost_model, "import_module", import_without_xgboost)
    model = xgboost_model.XGBoostForecastModel()

    with pytest.raises(OptionalDependencyError, match="xgboost"):
        model.fit(_weekly_series(), ForecastTarget.DEMAND)


class _FakeProphet:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.regressors: list[str] = []
        self.fitted_mean = 0.0

    def add_regressor(self, name: str) -> None:
        self.regressors.append(name)

    def fit(self, frame: pd.DataFrame) -> _FakeProphet:
        self.fitted_mean = float(frame["y"].mean())
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"yhat": [self.fitted_mean] * len(frame)})


class _FakeXGBRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def fit(self, features: Any, target: Any) -> _FakeXGBRegressor:
        del features
        self.fitted_mean_ = float(np.mean(target))
        return self

    def predict(self, features: Any) -> np.ndarray:
        return np.repeat(self.fitted_mean_, features.shape[0])


def test_prophet_adapter_maps_regressors_and_bounds_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations = tuple(
        _observation(
            item.date,
            demand=item.demand,
            feature=float(index),
        )
        for index, item in enumerate(_weekly_series())
    )
    monkeypatch.setattr(
        prophet_model.ProphetForecastModel,
        "_load_prophet",
        staticmethod(lambda: _FakeProphet),
    )
    model = prophet_model.ProphetForecastModel().fit(observations, ForecastTarget.OCCUPANCY)
    next_date = observations[-1].date + timedelta(days=1)

    predictions = model.predict((FutureRow("property-1", next_date, {"event_intensity": 1.0}),))

    assert model.feature_names == ("event_intensity",)
    assert predictions[0].value == pytest.approx(0.5)
    assert 0.0 <= predictions[0].value <= 1.0


def test_xgboost_adapter_prepares_features_and_predicts_recursively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        xgboost_model.XGBoostForecastModel,
        "_load_xgboost",
        staticmethod(lambda: _FakeXGBRegressor),
    )
    observations = _weekly_series()
    model = xgboost_model.XGBoostForecastModel().fit(
        observations,
        ForecastTarget.DEMAND,
    )
    rows = tuple(
        FutureRow(
            "property-1",
            observations[-1].date + timedelta(days=index),
            {"market": "unseen-market", "event_intensity": None},
        )
        for index in range(1, 4)
    )

    first = model.predict(rows)
    second = model.predict(rows)

    assert first == second
    assert len(first) == 3
    assert all(point.value >= 0 for point in first)
    assert "lag_7" in model.feature_names


@pytest.mark.slow
def test_actual_prophet_vendor_fit_predict_smoke() -> None:
    observations = tuple(
        _observation(
            item.date,
            demand=item.demand,
            feature=float(index % 5),
        )
        for index, item in enumerate(_weekly_series(28))
    )
    model = prophet_model.ProphetForecastModel(
        minimum_rows=14,
        model_kwargs={
            "yearly_seasonality": False,
            "uncertainty_samples": 0,
            "n_changepoints": 3,
        },
    ).fit(observations, ForecastTarget.DEMAND)
    rows = tuple(
        FutureRow(
            "property-1",
            observations[-1].date + timedelta(days=index),
            {"event_intensity": float(index), "market": "coastal"},
        )
        for index in range(1, 4)
    )

    predictions = model.predict(rows)

    assert tuple(point.date for point in predictions) == tuple(row.date for row in rows)
    assert all(np.isfinite(point.value) and point.value >= 0 for point in predictions)


@pytest.mark.slow
def test_actual_xgboost_vendor_fit_predict_smoke() -> None:
    observations = _weekly_series(28)
    model = xgboost_model.XGBoostForecastModel(
        minimum_rows=14,
        model_kwargs={
            "n_estimators": 4,
            "max_depth": 2,
            "learning_rate": 0.1,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
        },
    ).fit(observations, ForecastTarget.DEMAND)
    rows = tuple(
        FutureRow(
            "property-1",
            observations[-1].date + timedelta(days=index),
            {"event_intensity": float(index), "market": "coastal"},
        )
        for index in range(1, 4)
    )

    first = model.predict(rows)
    second = model.predict(rows)

    assert first == second
    assert tuple(point.date for point in first) == tuple(row.date for row in rows)
    assert all(np.isfinite(point.value) and point.value >= 0 for point in first)


def test_disabled_trackers_do_not_import_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_import(name: str):
        raise AssertionError(f"unexpected import: {name}")

    import demand_forecast.forecasting.tracking as tracking

    monkeypatch.setattr(tracking, "import_module", unexpected_import)
    trackers = (
        NoOpExperimentTracker(),
        LazyMlflowTracker(
            tracking_uri="file:./unused",
            experiment_name="test",
            enabled=False,
        ),
    )
    for tracker in trackers:
        with tracker.run("unit-test") as run:
            run.log_params({"folds": 2})
            run.log_metrics({"mae": 0.0})
            run.set_tags({"target": "demand"})
