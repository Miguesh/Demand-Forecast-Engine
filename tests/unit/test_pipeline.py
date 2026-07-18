from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.errors import DataValidationError
from demand_forecast.ingestion.pipeline import CanonicalDataset, IngestionPipeline
from demand_forecast.ingestion.quality import DataQualityReport
from demand_forecast.ingestion.readers import read_table


def _observation() -> DailyObservation:
    return DailyObservation(
        property_id="property-1",
        date=date(2026, 1, 10),
        occupancy=0.5,
        demand=3.0,
        revenue=100.0,
        capacity_units=2,
        sellable_units=2,
        occupied_units=1,
        demand_is_proxy=False,
        features={"temperature_c": 20.0, "market": "new-york", "optional": None},
    )


def test_canonical_frame_roundtrip_preserves_targets_and_features() -> None:
    dataset = CanonicalDataset((_observation(),), DataQualityReport())

    restored = CanonicalDataset.from_frame(dataset.to_frame())

    assert restored.observations == dataset.observations
    assert restored.quality.is_valid is True
    assert restored.fingerprint == dataset.fingerprint


def test_canonical_from_frame_reports_all_missing_required_columns() -> None:
    with pytest.raises(DataValidationError, match="missing required columns") as error:
        CanonicalDataset.from_frame(pd.DataFrame({"property_id": ["property-1"]}))

    assert "occupancy" in str(error.value)
    assert "sellable_units" in str(error.value)


def test_empty_canonical_dataset_serializes_with_contract_columns() -> None:
    frame = CanonicalDataset((), DataQualityReport()).to_frame()

    assert frame.empty
    assert {
        "property_id",
        "date",
        "occupancy",
        "demand",
        "revenue",
        "capacity_units",
        "sellable_units",
        "occupied_units",
        "demand_is_proxy",
    } <= set(frame.columns)


def test_from_paths_reads_all_optional_sources_point_in_time(tmp_path: Path) -> None:
    target_date = date(2026, 1, 10)
    known_at = datetime(2026, 1, 1, tzinfo=UTC).isoformat()
    properties_path = tmp_path / "properties.csv"
    reservations_path = tmp_path / "reservations.csv"
    inventory_path = tmp_path / "inventory.csv"
    weather_path = tmp_path / "weather.csv"
    events_path = tmp_path / "events.csv"
    demand_path = tmp_path / "demand.csv"

    pd.DataFrame(
        [
            {
                "property_id": "property-1",
                "timezone": "UTC",
                "currency": "USD",
                "capacity_units": 2,
                "market": "new-york",
            }
        ]
    ).to_csv(properties_path, index=False)
    pd.DataFrame(
        [
            {
                "reservation_id": "reservation-1",
                "property_id": "property-1",
                "booked_at": datetime(2025, 12, 1, tzinfo=UTC).isoformat(),
                "check_in": target_date.isoformat(),
                "check_out": date(2026, 1, 11).isoformat(),
                "status": "confirmed",
                "total_revenue": 100,
                "currency": "USD",
                "units": 1,
            }
        ]
    ).to_csv(reservations_path, index=False)
    pd.DataFrame(
        [
            {
                "property_id": "property-1",
                "date": target_date,
                "capacity_units": 2,
                "sellable_units": 2,
                "known_at": known_at,
            }
        ]
    ).to_csv(inventory_path, index=False)
    pd.DataFrame(
        [
            {
                "property_id": "property-1",
                "date": target_date,
                "temperature_c": 20,
                "precipitation_mm": 0,
                "wind_speed_kph": 5,
                "available_at": known_at,
                "is_forecast": True,
            }
        ]
    ).to_csv(weather_path, index=False)
    pd.DataFrame(
        [
            {
                "event_id": "event-1",
                "name": "Known event",
                "start_date": target_date,
                "end_date": target_date,
                "announced_at": known_at,
                "market": "new-york",
                "intensity": 2,
            }
        ]
    ).to_csv(events_path, index=False)
    pd.DataFrame(
        [
            {
                "property_id": "property-1",
                "date": target_date,
                "demand_units": 4.5,
                "available_at": known_at,
                "source": "searches",
            }
        ]
    ).to_csv(demand_path, index=False)

    dataset = IngestionPipeline().from_paths(
        reservations_path=reservations_path,
        properties_path=properties_path,
        inventory_path=inventory_path,
        weather_path=weather_path,
        events_path=events_path,
        demand_signals_path=demand_path,
        start_date=target_date,
        end_date=target_date,
        as_of=datetime(2026, 1, 2, tzinfo=UTC),
    )

    assert len(dataset.observations) == 1
    observation = dataset.observations[0]
    assert observation.demand == 4.5
    assert observation.demand_is_proxy is False
    assert observation.features["temperature_c"] == 20
    assert observation.features["event_count"] == 1
    assert observation.features["event_intensity"] == 2


def test_read_table_supports_csv_and_parquet_and_rejects_bad_paths(tmp_path: Path) -> None:
    expected = pd.DataFrame({"property_id": ["property-1"], "value": [1]})
    csv_path = tmp_path / "data.csv"
    parquet_path = tmp_path / "data.parquet"
    text_path = tmp_path / "data.txt"
    expected.to_csv(csv_path, index=False)
    expected.to_parquet(parquet_path, index=False)
    text_path.write_text("unsupported", encoding="utf-8")

    pd.testing.assert_frame_equal(read_table(csv_path), expected)
    pd.testing.assert_frame_equal(read_table(parquet_path), expected)
    with pytest.raises(DataValidationError, match="Unsupported input format"):
        read_table(text_path)
    with pytest.raises(DataValidationError, match="Input file does not exist"):
        read_table(tmp_path / "missing.csv")
    with pytest.raises(DataValidationError, match="Input file does not exist"):
        read_table(tmp_path)
