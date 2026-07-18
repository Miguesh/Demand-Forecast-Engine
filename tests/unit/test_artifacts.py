from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from demand_forecast.application.dto import FutureRow, ModelMetadata
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.forecasting.seasonal_naive import SeasonalNaiveModel
from demand_forecast.infrastructure.artifacts import LocalModelArtifactRepository


def _series(property_id: str = "property-1") -> tuple[DailyObservation, ...]:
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
        )
        for index in range(14)
    )


def _metadata(
    observations: tuple[DailyObservation, ...],
    *,
    version: str,
    trained_at: datetime,
) -> ModelMetadata:
    return ModelMetadata(
        property_id=observations[0].property_id,
        target=ForecastTarget.DEMAND,
        model_name="seasonal_naive",
        model_version=version,
        trained_at=trained_at,
        training_rows=len(observations),
        training_start=observations[0].date,
        training_end=observations[-1].date,
        interval_coverage=0.9,
        metrics={"mae": 0.5, "interval_coverage": 0.9},
        data_fingerprint="data-v1",
        demand_is_proxy=True,
    )


def test_artifact_roundtrip_champion_and_listing(tmp_path: Path) -> None:
    repository = LocalModelArtifactRepository(tmp_path / "artifacts")
    observations = _series()
    model = SeasonalNaiveModel().fit(observations, ForecastTarget.DEMAND)
    first_metadata = _metadata(
        observations,
        version="v1",
        trained_at=datetime(2026, 2, 1, tzinfo=UTC),
    )

    assert repository.readiness() == (False, "no_champion_models")
    repository.save(model, first_metadata, (0.1, 0.2, 0.3), promote=True)

    loaded_model, loaded_metadata, residuals = repository.load(
        "property-1",
        ForecastTarget.DEMAND,
    )
    forecast_rows = tuple(
        FutureRow("property-1", observations[-1].date + timedelta(days=offset))
        for offset in range(1, 4)
    )
    assert loaded_model.predict(forecast_rows) == model.predict(forecast_rows)
    assert loaded_metadata == first_metadata
    assert residuals == (0.1, 0.2, 0.3)
    assert repository.readiness() == (True, "ready")

    second_metadata = _metadata(
        observations,
        version="v2",
        trained_at=datetime(2026, 2, 2, tzinfo=UTC),
    )
    repository.save(model, second_metadata, (0.2,), promote=False)

    summaries = repository.list_models()
    assert [item.model_version for item in summaries] == ["v2", "v1"]
    assert [item.is_champion for item in summaries] == [False, True]
    assert repository.load("property-1", ForecastTarget.DEMAND)[1].model_version == "v1"

    with pytest.raises(FileExistsError, match="model version already exists"):
        repository.save(model, second_metadata, (), promote=False)


def test_artifact_identifiers_cannot_escape_configured_root(tmp_path: Path) -> None:
    repository = LocalModelArtifactRepository(tmp_path / "artifacts")
    observations = _series(property_id="../../outside")
    model = SeasonalNaiveModel().fit(observations, ForecastTarget.DEMAND)
    metadata = _metadata(
        observations,
        version="../../version",
        trained_at=datetime(2026, 2, 1, tzinfo=UTC),
    )

    repository.save(model, metadata, (), promote=True)
    loaded = repository.load("../../outside", ForecastTarget.DEMAND, "../../version")

    assert loaded[1].property_id == "../../outside"
    assert loaded[1].model_version == "../../version"
    metadata_paths = tuple(repository.root.rglob("metadata.json"))
    assert len(metadata_paths) == 1
    assert repository.root in metadata_paths[0].resolve().parents
