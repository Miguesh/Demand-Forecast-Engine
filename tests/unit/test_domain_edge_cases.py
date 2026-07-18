from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from demand_forecast.domain.entities import (
    DailyObservation,
    Event,
    Forecast,
    ForecastPoint,
    InventoryDay,
    Property,
    Reservation,
)
from demand_forecast.domain.enums import ForecastTarget, ReservationStatus


def _reservation(**overrides: object) -> Reservation:
    values: dict[str, object] = {
        "reservation_id": "reservation-1",
        "property_id": "property-1",
        "booked_at": datetime(2026, 1, 1, tzinfo=UTC),
        "check_in": date(2026, 1, 10),
        "check_out": date(2026, 1, 11),
        "status": ReservationStatus.CONFIRMED,
        "total_revenue": 100.0,
        "currency": "USD",
        "units": 1,
    }
    values.update(overrides)
    return Reservation(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"units": 0}, "units must be at least 1"),
        ({"total_revenue": -1}, "total_revenue cannot be negative"),
        (
            {"booked_at": datetime(2026, 1, 11, tzinfo=UTC)},
            "booked_at cannot be after check_in",
        ),
    ],
)
def test_reservation_rejects_invalid_business_values(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _reservation(**overrides)


def test_inventory_and_event_reject_invalid_ranges() -> None:
    with pytest.raises(ValueError, match="inventory units cannot be negative"):
        InventoryDay("property-1", date(2026, 1, 1), -1, 0)
    with pytest.raises(ValueError, match="end_date cannot precede"):
        Event("event-1", "Event", date(2026, 1, 2), date(2026, 1, 1))
    with pytest.raises(ValueError, match="intensity cannot be negative"):
        Event("event-1", "Event", date(2026, 1, 1), date(2026, 1, 1), intensity=-1)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("occupancy", 1.1, "occupancy must be between"),
        ("demand", -1, "daily observation values cannot be negative"),
        ("revenue", -1, "daily observation values cannot be negative"),
        ("occupied_units", -1, "daily observation values cannot be negative"),
        ("sellable_units", 3, "sellable_units cannot exceed capacity_units"),
    ],
)
def test_daily_observation_rejects_invalid_values(
    field: str,
    value: float,
    message: str,
) -> None:
    values: dict[str, object] = {
        "property_id": "property-1",
        "date": date(2026, 1, 1),
        "occupancy": 0.5,
        "demand": 1,
        "revenue": 100,
        "capacity_units": 2,
        "sellable_units": 2,
        "occupied_units": 1,
    }
    values[field] = value

    with pytest.raises(ValueError, match=message):
        DailyObservation(**values)  # type: ignore[arg-type]


def test_mapping_fields_are_defensive_and_immutable() -> None:
    attributes: dict[str, str | int | float | bool | None] = {"pool": True}
    property_value = Property("property-1", "UTC", "USD", attributes=attributes)
    attributes["pool"] = False

    assert property_value.attributes["pool"] is True
    with pytest.raises(TypeError):
        property_value.attributes["pool"] = False  # type: ignore[index]

    point_components = {"data": 0.8}
    point = ForecastPoint(date(2026, 1, 2), 1, 0, 2, 0.8, point_components)
    point_components["data"] = 0
    forecast_metadata: dict[str, str | int | float | bool | None] = {"proxy": True}
    forecast = Forecast(
        property_id="property-1",
        target=ForecastTarget.DEMAND,
        model_name="seasonal_naive",
        model_version="v1",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        interval_coverage=0.9,
        points=(point,),
        metadata=forecast_metadata,
    )
    forecast_metadata["proxy"] = False

    assert point.confidence_components["data"] == 0.8
    assert forecast.metadata["proxy"] is True
    with pytest.raises(TypeError):
        forecast.metadata["proxy"] = False  # type: ignore[index]


@pytest.mark.parametrize("coverage", [0.0, 1.0])
def test_forecast_rejects_invalid_interval_coverage(coverage: float) -> None:
    with pytest.raises(ValueError, match="interval_coverage must be between"):
        Forecast(
            property_id="property-1",
            target=ForecastTarget.DEMAND,
            model_name="seasonal_naive",
            model_version="v1",
            generated_at=datetime(2026, 1, 1, tzinfo=UTC),
            interval_coverage=coverage,
            points=(),
        )
