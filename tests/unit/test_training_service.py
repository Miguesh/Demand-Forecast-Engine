from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta

import pytest

from demand_forecast.application.dto import ModelMetadata
from demand_forecast.application.services.training import (
    TrainingService,
    fingerprint_observations,
)
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ModelTrainingError
from demand_forecast.forecasting.seasonal_naive import SeasonalNaiveModel


def _series(
    length: int = 42,
    *,
    property_id: str = "property-1",
) -> tuple[DailyObservation, ...]:
    start = date(2026, 1, 1)
    return tuple(
        DailyObservation(
            property_id=property_id,
            date=start + timedelta(days=index),
            occupancy=(index % 7 + 1) / 10,
            demand=float(index % 7 + 1),
            revenue=float((index % 7 + 1) * 100),
            capacity_units=10,
            sellable_units=10,
            occupied_units=index % 7 + 1,
            demand_is_proxy=index == 0,
            features={"event_count": index % 2},
        )
        for index in range(length)
    )


class _Repository:
    def __init__(self) -> None:
        self.saved: list[tuple[object, ModelMetadata, tuple[float, ...], bool]] = []

    def save(
        self,
        model: object,
        metadata: ModelMetadata,
        calibration_residuals: Sequence[float],
        *,
        promote: bool,
    ) -> None:
        self.saved.append((model, metadata, tuple(calibration_residuals), promote))


class _Run:
    def __init__(self) -> None:
        self.params: dict[str, str | int | float | bool] = {}
        self.metrics: dict[str, float] = {}
        self.tags: dict[str, str] = {}

    def log_params(self, params: dict[str, str | int | float | bool]) -> None:
        self.params.update(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics.update(metrics)

    def log_artifact(self, path: object) -> None:
        del path

    def set_tags(self, tags: dict[str, str]) -> None:
        self.tags.update(tags)


class _Tracker:
    def __init__(self) -> None:
        self.run_names: list[str] = []
        self.initial_tags: list[dict[str, str]] = []
        self.runs: list[_Run] = []

    @contextmanager
    def run(
        self,
        name: str,
        *,
        tags: dict[str, str] | None = None,
    ) -> Iterator[_Run]:
        run = _Run()
        self.run_names.append(name)
        self.initial_tags.append(tags or {})
        self.runs.append(run)
        yield run


class _Clock:
    instant = datetime(2026, 2, 15, 12, tzinfo=UTC)

    def now(self) -> datetime:
        return self.instant


class _Metrics:
    def __init__(self) -> None:
        self.training: list[tuple[str, str, str, float]] = []

    def record_training(
        self,
        model_name: str,
        target: str,
        status: str,
        duration_seconds: float,
    ) -> None:
        self.training.append((model_name, target, status, duration_seconds))

    def record_forecast(
        self,
        model_name: str,
        target: str,
        horizon: int,
        duration_seconds: float,
    ) -> None:
        del model_name, target, horizon, duration_seconds

    def record_data_quality(self, check: str, failures: int) -> None:
        del check, failures


class _AlwaysFailModel:
    name = "broken"
    feature_names: tuple[str, ...] = ()

    def fit(
        self,
        observations: Sequence[DailyObservation],
        target: ForecastTarget,
    ) -> _AlwaysFailModel:
        del observations, target
        raise RuntimeError("deliberate candidate failure")


class _FinalFitFailure(_AlwaysFailModel):
    name = "seasonal_naive"


def _service() -> tuple[TrainingService, _Repository, _Tracker, _Metrics]:
    repository = _Repository()
    tracker = _Tracker()
    metrics = _Metrics()
    service = TrainingService(
        repository,  # type: ignore[arg-type]
        tracker,  # type: ignore[arg-type]
        _Clock(),
        metrics,
    )
    return service, repository, tracker, metrics


def test_training_service_backtests_promotes_and_records_lineage() -> None:
    service, repository, tracker, metrics = _service()
    observations = (*_series(), *_series(7, property_id="other-property"))

    outcome = service.train_and_promote(
        observations=observations,
        property_id="property-1",
        target=ForecastTarget.DEMAND,
        candidates={
            "seasonal_naive": SeasonalNaiveModel,
            "broken": _AlwaysFailModel,
        },
        minimum_train_size=28,
        validation_horizon=7,
        fold_step=7,
        max_folds=2,
    )

    assert outcome.champion.model_name == "seasonal_naive"
    assert outcome.champion.training_rows == 42
    assert outcome.champion.training_start == date(2026, 1, 1)
    assert outcome.champion.training_end == date(2026, 2, 11)
    assert outcome.champion.trained_at == _Clock.instant
    assert outcome.champion.model_version.startswith("20260215T120000Z-")
    assert outcome.champion.demand_is_proxy is True
    assert set(outcome.candidate_metrics) == {"seasonal_naive"}
    assert outcome.failed_candidates["broken"].startswith("RuntimeError:")

    assert len(repository.saved) == 1
    stored_model, stored_metadata, residuals, promoted = repository.saved[0]
    assert isinstance(stored_model, SeasonalNaiveModel)
    assert stored_metadata == outcome.champion
    assert residuals and all(value >= 0 for value in residuals)
    assert promoted is True

    assert tracker.run_names == ["train-property-1-demand"]
    assert len(tracker.initial_tags[0]["property_id_hash"]) == 12
    assert tracker.runs[0].params["training_rows"] == 42
    assert tracker.runs[0].tags["champion"] == "seasonal_naive"
    assert tracker.runs[0].tags["data_fingerprint"] == outcome.champion.data_fingerprint
    assert tracker.runs[0].metrics == dict(outcome.champion.metrics)
    assert metrics.training[0][:3] == ("seasonal_naive", "demand", "success")
    assert metrics.training[0][3] >= 0


def test_training_service_rejects_insufficient_data_and_empty_candidates() -> None:
    service, repository, tracker, metrics = _service()

    with pytest.raises(ModelTrainingError, match="at least 35 are required"):
        service.train_and_promote(
            observations=_series(34),
            property_id="property-1",
            target=ForecastTarget.DEMAND,
            candidates={"seasonal_naive": SeasonalNaiveModel},
        )
    with pytest.raises(ModelTrainingError, match="at least one candidate"):
        service.train_and_promote(
            observations=_series(),
            property_id="property-1",
            target=ForecastTarget.DEMAND,
            candidates={},
        )

    assert repository.saved == []
    assert tracker.runs == []
    assert metrics.training == []


def test_training_service_reports_final_champion_fit_failure() -> None:
    service, repository, _, metrics = _service()
    factory_calls = 0

    def factory() -> SeasonalNaiveModel | _FinalFitFailure:
        nonlocal factory_calls
        factory_calls += 1
        if factory_calls == 1:
            return SeasonalNaiveModel()
        return _FinalFitFailure()

    with pytest.raises(ModelTrainingError, match="failed final training") as error:
        service.train_and_promote(
            observations=_series(35),
            property_id="property-1",
            target=ForecastTarget.DEMAND,
            candidates={"seasonal_naive": factory},  # type: ignore[dict-item]
            minimum_train_size=28,
            validation_horizon=7,
            max_folds=1,
        )

    assert isinstance(error.value.__cause__, RuntimeError)
    assert repository.saved == []
    assert metrics.training[0][:3] == ("seasonal_naive", "demand", "failed")


def test_training_fingerprint_is_order_independent_and_content_sensitive() -> None:
    observations = _series(7)
    changed = (
        *observations[:-1],
        DailyObservation(
            property_id=observations[-1].property_id,
            date=observations[-1].date,
            occupancy=observations[-1].occupancy,
            demand=999,
            revenue=observations[-1].revenue,
            capacity_units=observations[-1].capacity_units,
            sellable_units=observations[-1].sellable_units,
            occupied_units=observations[-1].occupied_units,
            features=observations[-1].features,
        ),
    )

    assert fingerprint_observations(observations) == fingerprint_observations(
        tuple(reversed(observations))
    )
    assert fingerprint_observations(observations) != fingerprint_observations(changed)
