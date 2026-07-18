from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from demand_forecast.application.dto import FutureRow, ModelMetadata, ModelSummary, PointPrediction
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget


@runtime_checkable
class ForecastModel(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def feature_names(self) -> tuple[str, ...]: ...

    def fit(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> ForecastModel: ...

    def predict(self, rows: Sequence[FutureRow]) -> tuple[PointPrediction, ...]: ...


ModelFactory = Callable[[], ForecastModel]


class ModelArtifactRepository(Protocol):
    def save(
        self,
        model: ForecastModel,
        metadata: ModelMetadata,
        calibration_residuals: Sequence[float],
        *,
        promote: bool,
    ) -> None: ...

    def load(
        self,
        property_id: str,
        target: ForecastTarget,
        version: str | None = None,
    ) -> tuple[ForecastModel, ModelMetadata, tuple[float, ...]]: ...

    def list_models(self) -> tuple[ModelSummary, ...]: ...

    def readiness(self) -> tuple[bool, str]: ...


class ExperimentRun(Protocol):
    def log_params(self, params: dict[str, str | int | float | bool]) -> None: ...

    def log_metrics(self, metrics: dict[str, float]) -> None: ...

    def log_artifact(self, path: Path) -> None: ...

    def set_tags(self, tags: dict[str, str]) -> None: ...


class ExperimentTracker(Protocol):
    def run(
        self, name: str, *, tags: dict[str, str] | None = None
    ) -> AbstractContextManager[ExperimentRun]: ...


class Clock(Protocol):
    def now(self) -> datetime: ...


class MetricsSink(Protocol):
    def record_forecast(
        self, model_name: str, target: str, horizon: int, duration_seconds: float
    ) -> None: ...

    def record_training(
        self, model_name: str, target: str, status: str, duration_seconds: float
    ) -> None: ...

    def record_data_quality(self, check: str, failures: int) -> None: ...


class ClosableIterator(Iterator[Any], Protocol):
    def close(self) -> None: ...
