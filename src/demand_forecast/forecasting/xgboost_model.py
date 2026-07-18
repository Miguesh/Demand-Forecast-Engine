"""Lazy global-tree adapter with recursive leakage-safe lag generation."""

from __future__ import annotations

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
from demand_forecast.forecasting.features import (
    TabularFeatureSpec,
    feature_record,
    infer_feature_spec,
    training_feature_rows,
)


class XGBoostForecastModel:
    """A deterministic XGBoost regressor for one property's daily series."""

    def __init__(
        self,
        *,
        minimum_rows: int = 14,
        random_state: int = 42,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.minimum_rows = minimum_rows
        self.random_state = random_state
        self.model_kwargs = dict(model_kwargs or {})
        self._pipeline: Any | None = None
        self._property_id: str | None = None
        self._target: ForecastTarget | None = None
        self._training_end: Any | None = None
        self._series_start: Any | None = None
        self._history: dict[Any, float] = {}
        self._spec = TabularFeatureSpec((), ())

    @property
    def name(self) -> str:
        return "xgboost"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._spec.feature_names

    @staticmethod
    def _load_xgboost() -> type[Any]:
        try:
            module = import_module("xgboost")
        except ImportError as exc:
            raise OptionalDependencyError("xgboost", extra="xgboost") from exc
        return cast(type[Any], module.XGBRegressor)

    def fit(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> XGBoostForecastModel:
        ordered, property_id = validate_observations(
            observations,
            minimum_rows=self.minimum_rows,
        )
        regressor_class = self._load_xgboost()
        pandas = import_module("pandas")
        compose = import_module("sklearn.compose")
        impute = import_module("sklearn.impute")
        pipeline_module = import_module("sklearn.pipeline")
        preprocessing = import_module("sklearn.preprocessing")

        spec = infer_feature_spec(ordered)
        records, raw_targets = training_feature_rows(ordered, target, spec)
        frame = pandas.DataFrame.from_records(records, columns=spec.feature_names)
        targets = [transform_target(value, target) for value in raw_targets]

        numeric_pipeline = pipeline_module.Pipeline(
            [("imputer", impute.SimpleImputer(strategy="median", keep_empty_features=True))]
        )
        transformers: list[tuple[str, Any, tuple[str, ...]]] = [
            ("numeric", numeric_pipeline, spec.numeric_model_features)
        ]
        if spec.categorical:
            categorical_pipeline = pipeline_module.Pipeline(
                [
                    (
                        "encoder",
                        preprocessing.OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                    )
                ]
            )
            transformers.append(("categorical", categorical_pipeline, spec.categorical))
        preprocessor = compose.ColumnTransformer(transformers, remainder="drop")

        kwargs: dict[str, Any] = {
            "objective": "reg:squarederror",
            "n_estimators": 120,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": 1,
            "verbosity": 0,
        }
        kwargs.update(self.model_kwargs)
        estimator = regressor_class(**kwargs)
        fitted_pipeline = pipeline_module.Pipeline(
            [("features", preprocessor), ("estimator", estimator)]
        )
        fitted_pipeline.fit(frame, targets)

        self._pipeline = fitted_pipeline
        self._property_id = property_id
        self._target = target
        self._training_end = ordered[-1].date
        self._series_start = ordered[0].date
        self._history = {item.date: target_value(item, target) for item in ordered}
        self._spec = spec
        return self

    def predict(self, rows: Sequence[FutureRow]) -> tuple[PointPrediction, ...]:
        if (
            self._pipeline is None
            or self._property_id is None
            or self._target is None
            or self._training_end is None
            or self._series_start is None
        ):
            raise ForecastInputError("XGBoost model has not been fitted")
        ordered = validate_future_rows(
            rows,
            property_id=self._property_id,
            training_end=self._training_end,
            contiguous=True,
        )
        if not ordered:
            return ()
        pandas = import_module("pandas")
        history = dict(self._history)
        points: list[PointPrediction] = []
        for row in ordered:
            record = feature_record(
                row,
                spec=self._spec,
                history=history,
                series_start=self._series_start,
            )
            frame = pandas.DataFrame.from_records([record], columns=self._spec.feature_names)
            transformed = float(self._pipeline.predict(frame)[0])
            value = bound_prediction(inverse_target(transformed, self._target), self._target)
            history[row.date] = value
            points.append(PointPrediction(row.date, value))
        return tuple(points)
