"""Experiment tracking adapters with a dependency-free disabled path."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

from demand_forecast.application.ports import ExperimentRun
from demand_forecast.forecasting.errors import OptionalDependencyError


class NoOpExperimentRun:
    """An experiment run that intentionally discards all telemetry."""

    def log_params(self, params: dict[str, str | int | float | bool]) -> None:
        del params

    def log_metrics(self, metrics: dict[str, float]) -> None:
        del metrics

    def log_artifact(self, path: Path) -> None:
        del path

    def set_tags(self, tags: dict[str, str]) -> None:
        del tags


class NoOpExperimentTracker:
    """Default tracker for tests and deployments where tracking is disabled."""

    @contextmanager
    def run(
        self,
        name: str,
        *,
        tags: dict[str, str] | None = None,
    ) -> Iterator[ExperimentRun]:
        del name, tags
        yield NoOpExperimentRun()


class _MlflowExperimentRun:
    def __init__(self, mlflow: Any) -> None:
        self._mlflow = mlflow

    def log_params(self, params: dict[str, str | int | float | bool]) -> None:
        self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self._mlflow.log_metrics(metrics)

    def log_artifact(self, path: Path) -> None:
        self._mlflow.log_artifact(str(path))

    def set_tags(self, tags: dict[str, str]) -> None:
        self._mlflow.set_tags(tags)


class LazyMlflowTracker:
    """Import and configure MLflow only when an enabled run is opened."""

    def __init__(
        self,
        *,
        tracking_uri: str,
        experiment_name: str,
        enabled: bool = True,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.enabled = enabled

    @contextmanager
    def run(
        self,
        name: str,
        *,
        tags: dict[str, str] | None = None,
    ) -> Iterator[ExperimentRun]:
        if not self.enabled:
            yield NoOpExperimentRun()
            return
        try:
            mlflow = import_module("mlflow")
        except ImportError as exc:
            raise OptionalDependencyError("mlflow", extra="tracking") from exc
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        with mlflow.start_run(run_name=name, tags=tags):
            yield _MlflowExperimentRun(mlflow)
