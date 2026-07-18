from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal

import pandas as pd
import pytest

from demand_forecast.domain.errors import DataValidationError
from demand_forecast.ingestion.contracts import (
    DemandSignalRecord,
    EventRecord,
    InventoryRecord,
    PropertyRecord,
    ReservationRecord,
    WeatherRecord,
)
from demand_forecast.ingestion.normalizer import normalize_property_days
from demand_forecast.ingestion.pipeline import IngestionPipeline
from demand_forecast.ingestion.readers import parse_records


def test_schema_errors_include_source_row_and_field() -> None:
    frame = pd.DataFrame(
        [
            {
                "reservation_id": "reservation-1",
                "property_id": "property-1",
                "booked_at": "2026-01-01T00:00:00",
                "check_in": "2026-01-10",
                "check_out": "2026-01-11",
                "status": "confirmed",
                "total_revenue": "100.00",
                "currency": "usd",
                "units": 1,
            }
        ]
    )

    with pytest.raises(DataValidationError) as error:
        parse_records(frame, ReservationRecord, source="reservations")

    assert "reservations failed schema validation" in str(error.value)
    assert {(item["row"], item["field"]) for item in error.value.errors} >= {
        (2, "booked_at"),
        (2, "currency"),
    }


def test_three_night_stay_excludes_checkout_date(
    property_record: PropertyRecord,
    reservation_factory: Callable[..., ReservationRecord],
) -> None:
    reservation = reservation_factory(
        check_in=date(2026, 1, 10),
        check_out=date(2026, 1, 13),
        total_revenue=Decimal("300.00"),
    )

    observations, issues = normalize_property_days((reservation,), (property_record,))

    assert not issues
    assert [item.date for item in observations] == [
        date(2026, 1, 10),
        date(2026, 1, 11),
        date(2026, 1, 12),
    ]
    assert date(2026, 1, 13) not in {item.date for item in observations}
    assert [item.revenue for item in observations] == [100.0, 100.0, 100.0]


def test_cancelled_reservation_is_excluded_from_occupancy_demand_and_revenue(
    property_record: PropertyRecord,
    reservation_factory: Callable[..., ReservationRecord],
) -> None:
    active = reservation_factory(total_revenue=Decimal("100.00"))
    cancelled = reservation_factory(
        reservation_id="reservation-2",
        status="cancelled",
        total_revenue=Decimal("900.00"),
    )

    observations, _ = normalize_property_days((active, cancelled), (property_record,))

    assert len(observations) == 1
    assert observations[0].occupied_units == 1
    assert observations[0].occupancy == 0.5
    assert observations[0].demand == 1.0
    assert observations[0].revenue == 100.0


def test_as_of_excludes_external_signals_that_were_not_yet_available(
    property_record: PropertyRecord,
) -> None:
    target_date = date(2026, 7, 10)
    cutoff = datetime(2026, 7, 1, 12, tzinfo=UTC)
    before = datetime(2026, 6, 30, 12, tzinfo=UTC)
    after = datetime(2026, 7, 2, 12, tzinfo=UTC)

    observations, _ = normalize_property_days(
        (),
        (property_record,),
        inventory=(
            InventoryRecord(
                property_id=property_record.property_id,
                date=target_date,
                capacity_units=4,
                sellable_units=2,
                known_at=before,
            ),
            InventoryRecord(
                property_id=property_record.property_id,
                date=target_date,
                capacity_units=4,
                sellable_units=1,
                known_at=after,
            ),
        ),
        weather=(
            WeatherRecord(
                property_id=property_record.property_id,
                date=target_date,
                temperature_c=20,
                available_at=before,
                is_forecast=True,
            ),
            WeatherRecord(
                property_id=property_record.property_id,
                date=target_date,
                temperature_c=99,
                available_at=after,
                is_forecast=False,
            ),
        ),
        events=(
            EventRecord(
                event_id="known-event",
                name="Known event",
                start_date=target_date,
                end_date=target_date,
                announced_at=before,
                market=property_record.market,
                intensity=2,
            ),
            EventRecord(
                event_id="future-event",
                name="Future event",
                start_date=target_date,
                end_date=target_date,
                announced_at=after,
                market=property_record.market,
                intensity=50,
            ),
        ),
        demand_signals=(
            DemandSignalRecord(
                property_id=property_record.property_id,
                date=target_date,
                demand_units=3,
                available_at=before,
                source="known-source",
            ),
            DemandSignalRecord(
                property_id=property_record.property_id,
                date=target_date,
                demand_units=99,
                available_at=after,
                source="future-source",
            ),
        ),
        start_date=target_date,
        end_date=target_date,
        as_of=cutoff,
    )

    assert len(observations) == 1
    observation = observations[0]
    assert observation.capacity_units == 4
    assert observation.sellable_units == 2
    assert observation.demand == 3
    assert observation.demand_is_proxy is False
    assert observation.features["temperature_c"] == 20
    assert observation.features["weather_is_forecast"] is True
    assert observation.features["event_count"] == 1
    assert observation.features["event_intensity"] == 2


def test_identical_duplicate_is_deduplicated_with_warning(
    property_record: PropertyRecord,
    reservation_factory: Callable[..., ReservationRecord],
) -> None:
    reservation = reservation_factory()

    observations, issues = normalize_property_days(
        (reservation, reservation),
        (property_record,),
    )

    assert observations[0].occupied_units == 1
    assert [item.code for item in issues] == ["duplicate_reservation_deduplicated"]


def test_conflicting_duplicate_is_rejected(
    property_record: PropertyRecord,
    reservation_factory: Callable[..., ReservationRecord],
) -> None:
    original = reservation_factory()
    conflict = original.model_copy(update={"total_revenue": Decimal("200.00")})

    with pytest.raises(DataValidationError, match="conflicting duplicate reservation_id"):
        normalize_property_days((original, conflict), (property_record,))


def test_overbooking_fails_projection(
    property_record: PropertyRecord,
    reservation_factory: Callable[..., ReservationRecord],
) -> None:
    constrained_property = property_record.model_copy(update={"capacity_units": 1})
    reservation = reservation_factory(units=2)

    with pytest.raises(DataValidationError, match="data-quality checks") as error:
        normalize_property_days((reservation,), (constrained_property,))

    assert [item["code"] for item in error.value.errors] == ["overbooked_inventory"]


def test_zero_sellable_inventory_is_excluded_with_warning(
    property_record: PropertyRecord,
    reservation_factory: Callable[..., ReservationRecord],
) -> None:
    reservation = reservation_factory()
    inventory = InventoryRecord(
        property_id=property_record.property_id,
        date=reservation.check_in,
        capacity_units=2,
        sellable_units=0,
    )

    observations, issues = normalize_property_days(
        (reservation,),
        (property_record,),
        inventory=(inventory,),
    )

    assert observations == ()
    assert [item.code for item in issues] == ["zero_sellable_inventory"]


def test_data_fingerprint_is_order_independent_and_content_sensitive(
    property_record: PropertyRecord,
    reservation_factory: Callable[..., ReservationRecord],
) -> None:
    first = reservation_factory()
    second = reservation_factory(
        reservation_id="reservation-2",
        check_in=date(2026, 1, 11),
        check_out=date(2026, 1, 12),
        total_revenue=Decimal("200.00"),
    )
    pipeline = IngestionPipeline()

    forward = pipeline.run(reservations=(first, second), properties=(property_record,))
    reversed_order = pipeline.run(reservations=(second, first), properties=(property_record,))
    changed = pipeline.run(
        reservations=(first, second.model_copy(update={"total_revenue": Decimal("201.00")})),
        properties=(property_record,),
    )

    assert forward.fingerprint == reversed_order.fingerprint
    assert forward.fingerprint != changed.fingerprint
    assert len(forward.fingerprint) == 64
