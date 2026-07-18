from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

from demand_forecast.application.dto import FutureRow, PointPrediction
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.evaluation.backtesting import RollingOriginSplitter, run_backtest
from demand_forecast.evaluation.comparison import compare_candidates
from demand_forecast.forecasting.seasonal_naive import SeasonalNaiveModel


def _series(length: int = 49) -> tuple[DailyObservation, ...]:
    start = date(2025, 1, 1)
    return tuple(
        DailyObservation(
            property_id="property-1",
            date=start + timedelta(days=index),
            occupancy=0.5,
            demand=float(index % 7 + 1),
            revenue=float(index % 7 + 1) * 100.0,
            capacity_units=2,
            sellable_units=2,
            occupied_units=1,
        )
        for index in range(length)
    )


class ConstantModel:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    @property
    def name(self) -> str:
        return "constant"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return ()

    def fit(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> ConstantModel:
        del observations, target
        return self

    def predict(self, rows: Sequence[FutureRow]) -> tuple[PointPrediction, ...]:
        return tuple(PointPrediction(row.date, self.value) for row in rows)


class FailingModel(ConstantModel):
    def fit(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> FailingModel:
        del observations, target
        raise RuntimeError("candidate failed")


def test_rolling_origin_folds_never_cross_the_origin() -> None:
    observations = _series()
    splitter = RollingOriginSplitter(
        minimum_train_size=28,
        horizon=7,
        step=7,
        max_folds=2,
    )

    folds = splitter.split(observations)

    assert len(folds) == 2
    for fold in folds:
        assert max(item.date for item in fold.train) == fold.origin
        assert fold.origin < min(item.date for item in fold.test)
        assert not ({item.date for item in fold.train} & {item.date for item in fold.test})


def test_backtest_uses_fresh_models_and_out_of_fold_predictions() -> None:
    observations = _series()
    created: list[SeasonalNaiveModel] = []

    def factory() -> SeasonalNaiveModel:
        model = SeasonalNaiveModel()
        created.append(model)
        return model

    splitter = RollingOriginSplitter(minimum_train_size=28, horizon=7, step=7)
    result = run_backtest(factory, observations, ForecastTarget.DEMAND, splitter)

    assert len(created) == len(result.folds)
    assert result.metrics["mae"] == 0.0
    assert all(point.actual == point.predicted for point in result.points)


def test_comparison_keeps_baseline_and_isolates_failed_candidates() -> None:
    observations = _series()
    splitter = RollingOriginSplitter(
        minimum_train_size=28,
        horizon=7,
        step=7,
        max_folds=2,
    )

    result = compare_candidates(
        {
            "seasonal_naive": SeasonalNaiveModel,
            "constant": ConstantModel,
            "broken": FailingModel,
        },
        observations,
        ForecastTarget.DEMAND,
        splitter,
    )

    assert result.champion_name == "seasonal_naive"
    assert result.baseline_improvement == 0.0
    assert "broken" in result.failed_candidates
    assert set(result.candidates) == {"seasonal_naive", "constant"}
