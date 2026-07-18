from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from demand_forecast.domain.entities import ForecastPoint, InventoryDay, Property, Reservation
from demand_forecast.domain.enums import ReservationStatus


def test_property_rejects_blank_identity_and_invalid_capacity() -> None:
    with pytest.raises(ValueError, match="property_id cannot be blank"):
        Property(property_id=" ", timezone="UTC", currency="USD")

    with pytest.raises(ValueError, match="capacity_units must be at least 1"):
        Property(property_id="property-1", timezone="UTC", currency="USD", capacity_units=0)


def test_reservation_requires_checkout_after_checkin() -> None:
    with pytest.raises(ValueError, match="check_out must be after check_in"):
        Reservation(
            reservation_id="reservation-1",
            property_id="property-1",
            booked_at=datetime(2026, 1, 1, tzinfo=UTC),
            check_in=date(2026, 1, 10),
            check_out=date(2026, 1, 10),
            status=ReservationStatus.CONFIRMED,
            total_revenue=100.0,
            currency="USD",
        )


def test_inventory_rejects_sellable_units_above_capacity() -> None:
    with pytest.raises(ValueError, match="sellable_units cannot exceed capacity_units"):
        InventoryDay(
            property_id="property-1",
            date=date(2026, 1, 10),
            capacity_units=1,
            sellable_units=2,
        )


def test_forecast_point_requires_ordered_interval_and_bounded_confidence() -> None:
    with pytest.raises(ValueError, match="lower <= value <= upper"):
        ForecastPoint(date=date(2026, 1, 10), value=2, lower=3, upper=4, confidence=0.8)

    with pytest.raises(ValueError, match="confidence must be between 0 and 1"):
        ForecastPoint(date=date(2026, 1, 10), value=2, lower=1, upper=3, confidence=1.1)
