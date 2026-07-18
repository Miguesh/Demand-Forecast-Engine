from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from demand_forecast.ingestion.contracts import PropertyRecord, ReservationRecord


@pytest.fixture
def property_record() -> PropertyRecord:
    return PropertyRecord(
        property_id="property-1",
        timezone="America/New_York",
        currency="USD",
        capacity_units=2,
        market="new-york",
    )


@pytest.fixture
def reservation_factory() -> Callable[..., ReservationRecord]:
    def make(**overrides: object) -> ReservationRecord:
        values: dict[str, object] = {
            "reservation_id": "reservation-1",
            "property_id": "property-1",
            "booked_at": datetime(2025, 12, 1, 12, tzinfo=UTC),
            "check_in": date(2026, 1, 10),
            "check_out": date(2026, 1, 11),
            "status": "confirmed",
            "total_revenue": Decimal("100.00"),
            "currency": "USD",
            "units": 1,
        }
        values.update(overrides)
        return ReservationRecord.model_validate(values)

    return make
