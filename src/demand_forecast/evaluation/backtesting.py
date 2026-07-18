"""Expanding-window rolling-origin backtesting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

from demand_forecast.application.dto import FutureRow
from demand_forecast.application.ports import ModelFactory
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ModelTrainingError
from demand_forecast.evaluation.metrics import evaluate_predictions
from demand_forecast.forecasting._shared import target_value, validate_observations


@dataclass(frozen=True, slots=True)
class BacktestFold:
    fold_id: int
    origin: date
    train: tuple[DailyObservation, ...]
    test: tuple[DailyObservation, ...]


@dataclass(frozen=True, slots=True)
class BacktestPoint:
    fold_id: int
    horizon: int
    date: date
    actual: float
    predicted: float

    @property
    def residual(self) -> float:
        return self.actual - self.predicted


@dataclass(frozen=True, slots=True)
class BacktestResult:
    model_name: str
    target: ForecastTarget
    folds: tuple[BacktestFold, ...]
    points: tuple[BacktestPoint, ...]
    metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    @property
    def residuals(self) -> tuple[float, ...]:
        return tuple(point.residual for point in self.points)


class RollingOriginSplitter:
    """Create aligned expanding training windows and fixed forecast horizons."""

    def __init__(
        self,
        *,
        minimum_train_size: int,
        horizon: int,
        step: int = 7,
        max_folds: int | None = None,
    ) -> None:
        if minimum_train_size < 1 or horizon < 1 or step < 1:
            raise ValueError("minimum_train_size, horizon, and step must be positive")
        if max_folds is not None and max_folds < 1:
            raise ValueError("max_folds must be positive when supplied")
        self.minimum_train_size = minimum_train_size
        self.horizon = horizon
        self.step = step
        self.max_folds = max_folds

    def split(self, observations: Sequence[DailyObservation]) -> tuple[BacktestFold, ...]:
        ordered, _ = validate_observations(observations)
        folds: list[BacktestFold] = []
        cutoff = self.minimum_train_size
        while cutoff + self.horizon <= len(ordered):
            train = ordered[:cutoff]
            test = ordered[cutoff : cutoff + self.horizon]
            folds.append(BacktestFold(len(folds), train[-1].date, train, test))
            cutoff += self.step
        if self.max_folds is not None:
            folds = folds[-self.max_folds :]
            folds = [
                BacktestFold(index, fold.origin, fold.train, fold.test)
                for index, fold in enumerate(folds)
            ]
        if not folds:
            raise ModelTrainingError(
                "insufficient observations for the configured temporal backtest"
            )
        return tuple(folds)


def run_backtest(
    factory: ModelFactory,
    observations: Sequence[DailyObservation],
    target: ForecastTarget,
    splitter: RollingOriginSplitter,
) -> BacktestResult:
    """Fit a fresh candidate in each fold and aggregate out-of-fold predictions."""

    folds = splitter.split(observations)
    points: list[BacktestPoint] = []
    model_name: str | None = None
    for fold in folds:
        model = factory()
        model_name = model.name
        model.fit(fold.train, target)
        future_rows = tuple(
            FutureRow(item.property_id, item.date, item.features) for item in fold.test
        )
        predictions = model.predict(future_rows)
        by_date = {point.date: point.value for point in predictions}
        if len(by_date) != len(fold.test) or any(item.date not in by_date for item in fold.test):
            raise ModelTrainingError(
                f"candidate {model.name!r} did not return exactly one prediction per test row"
            )
        for horizon, item in enumerate(fold.test, start=1):
            points.append(
                BacktestPoint(
                    fold_id=fold.fold_id,
                    horizon=horizon,
                    date=item.date,
                    actual=target_value(item, target),
                    predicted=float(by_date[item.date]),
                )
            )
    actual = [point.actual for point in points]
    predicted = [point.predicted for point in points]
    metrics = evaluate_predictions(actual, predicted)
    if model_name is None:
        raise ModelTrainingError("backtest did not create a model")
    return BacktestResult(model_name, target, folds, tuple(points), metrics)
