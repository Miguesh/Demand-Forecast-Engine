from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import holidays

from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ReservationStatus
from demand_forecast.domain.errors import DataValidationError
from demand_forecast.ingestion.contracts import (
    DemandSignalRecord,
    EventRecord,
    InventoryRecord,
    PropertyRecord,
    ReservationRecord,
    WeatherRecord,
)
from demand_forecast.ingestion.quality import DataQualityIssue, IssueSeverity

ACTIVE_STATUSES = {ReservationStatus.CONFIRMED, ReservationStatus.COMPLETED}


def _dates(start: date, end_exclusive: date) -> tuple[date, ...]:
    return tuple(start + timedelta(days=offset) for offset in range((end_exclusive - start).days))


def _allocate_revenue(total: Decimal, nights: int) -> tuple[Decimal, ...]:
    if nights < 1:
        return ()
    share = total / Decimal(nights)
    values = [share] * nights
    values[-1] = total - sum(values[:-1], start=Decimal("0"))
    return tuple(values)


def normalize_property_days(
    reservations: Sequence[ReservationRecord],
    properties: Sequence[PropertyRecord],
    *,
    inventory: Sequence[InventoryRecord] = (),
    weather: Sequence[WeatherRecord] = (),
    events: Sequence[EventRecord] = (),
    demand_signals: Sequence[DemandSignalRecord] = (),
    start_date: date | None = None,
    end_date: date | None = None,
    as_of: datetime | None = None,
) -> tuple[tuple[DailyObservation, ...], tuple[DataQualityIssue, ...]]:
    cutoff = as_of or datetime.max.replace(tzinfo=UTC)
    if cutoff.tzinfo is None:
        raise DataValidationError("as_of must include a UTC offset")

    property_by_id = {property_row.property_id: property_row for property_row in properties}
    if len(property_by_id) != len(properties):
        raise DataValidationError("properties contains duplicate property_id values")
    if not property_by_id:
        raise DataValidationError("at least one property is required")

    seen_reservations: dict[str, ReservationRecord] = {}
    issues: list[DataQualityIssue] = []
    for reservation_row in reservations:
        if reservation_row.property_id not in property_by_id:
            raise DataValidationError(
                f"reservation {reservation_row.reservation_id!r} references unknown property "
                f"{reservation_row.property_id!r}"
            )
        previous = seen_reservations.get(reservation_row.reservation_id)
        if previous is not None and previous != reservation_row:
            raise DataValidationError(
                f"conflicting duplicate reservation_id {reservation_row.reservation_id!r}"
            )
        if previous is not None:
            issues.append(
                DataQualityIssue(
                    code="duplicate_reservation_deduplicated",
                    message="Identical reservation row was ignored",
                    severity=IssueSeverity.WARNING,
                    source="reservations",
                    property_id=reservation_row.property_id,
                )
            )
        seen_reservations[reservation_row.reservation_id] = reservation_row

    active_reservations = [
        reservation_row
        for reservation_row in seen_reservations.values()
        if reservation_row.booked_at <= cutoff
        and (
            reservation_row.source_updated_at is None or reservation_row.source_updated_at <= cutoff
        )
    ]

    known_inventory = [
        inventory_row
        for inventory_row in inventory
        if inventory_row.known_at is None or inventory_row.known_at <= cutoff
    ]
    known_weather = [weather_row for weather_row in weather if weather_row.available_at <= cutoff]
    known_events = [event_row for event_row in events if event_row.announced_at <= cutoff]
    known_demand = [
        signal_row for signal_row in demand_signals if signal_row.available_at <= cutoff
    ]

    date_candidates: list[date] = []
    for reservation_row in active_reservations:
        date_candidates.extend(
            (reservation_row.check_in, reservation_row.check_out - timedelta(days=1))
        )
    date_candidates.extend(inventory_row.date for inventory_row in known_inventory)
    date_candidates.extend(weather_row.date for weather_row in known_weather)
    date_candidates.extend(signal_row.date for signal_row in known_demand)
    if start_date is None:
        if not date_candidates:
            raise DataValidationError("cannot infer start_date from empty source data")
        start_date = min(date_candidates)
    if end_date is None:
        if not date_candidates:
            raise DataValidationError("cannot infer end_date from empty source data")
        end_date = max(date_candidates)
    if end_date < start_date:
        raise DataValidationError("end_date cannot precede start_date")

    occupied: dict[tuple[str, date], int] = defaultdict(int)
    revenue: dict[tuple[str, date], Decimal] = defaultdict(lambda: Decimal("0"))
    for reservation in active_reservations:
        if reservation.status not in ACTIVE_STATUSES:
            continue
        nights = _dates(reservation.check_in, reservation.check_out)
        allocations = _allocate_revenue(reservation.total_revenue, len(nights))
        for stay_date, nightly_revenue in zip(nights, allocations, strict=True):
            occupied[(reservation.property_id, stay_date)] += reservation.units
            revenue[(reservation.property_id, stay_date)] += nightly_revenue

    inventory_by_key = {
        (inventory_row.property_id, inventory_row.date): inventory_row
        for inventory_row in known_inventory
    }
    demand_by_key = {
        (signal_row.property_id, signal_row.date): signal_row for signal_row in known_demand
    }

    weather_by_key: dict[tuple[str, date], WeatherRecord] = {}
    for weather_row in sorted(known_weather, key=lambda value: value.available_at):
        weather_by_key[(weather_row.property_id, weather_row.date)] = weather_row

    observations: list[DailyObservation] = []
    for property_id, property_record in sorted(property_by_id.items()):
        try:
            holiday_calendar = holidays.country_holidays(
                property_record.country_code,
                subdiv=property_record.subdivision,
                years=range(start_date.year, end_date.year + 1),
            )
        except (KeyError, NotImplementedError) as exc:
            raise DataValidationError(
                f"unsupported holiday calendar for country {property_record.country_code!r}"
            ) from exc
        for target_date in _dates(start_date, end_date + timedelta(days=1)):
            key = (property_id, target_date)
            inventory_day = inventory_by_key.get(key)
            capacity = (
                inventory_day.capacity_units if inventory_day else property_record.capacity_units
            )
            sellable = (
                inventory_day.sellable_units if inventory_day else property_record.capacity_units
            )
            occupied_units = occupied[key]
            if sellable == 0:
                issues.append(
                    DataQualityIssue(
                        code="zero_sellable_inventory",
                        message=(
                            "Day excluded because occupancy is not applicable with zero sellable "
                            "units"
                        ),
                        severity=IssueSeverity.WARNING,
                        source="inventory",
                        property_id=property_id,
                        date=target_date.isoformat(),
                    )
                )
                continue
            if occupied_units > sellable:
                issues.append(
                    DataQualityIssue(
                        code="overbooked_inventory",
                        message=(
                            f"Occupied units ({occupied_units}) exceed sellable units ({sellable})"
                        ),
                        severity=IssueSeverity.ERROR,
                        source="reservations",
                        property_id=property_id,
                        date=target_date.isoformat(),
                    )
                )
                continue

            demand_signal = demand_by_key.get(key)
            demand = demand_signal.demand_units if demand_signal else float(occupied_units)
            features: dict[str, str | int | float | bool | None] = {
                "timezone": property_record.timezone,
                "currency": property_record.currency,
                "capacity_units": capacity,
                "accommodation_type": property_record.accommodation_type,
                "bedrooms": property_record.bedrooms,
                "bathrooms": property_record.bathrooms,
                "max_guests": property_record.max_guests,
                "latitude": property_record.latitude,
                "longitude": property_record.longitude,
                "market": property_record.market,
                "country_code": property_record.country_code,
                "subdivision": property_record.subdivision,
                "is_holiday": int(target_date in holiday_calendar),
                "holiday_name": holiday_calendar.get(target_date),
            }
            weather_day = weather_by_key.get(key)
            if weather_day:
                features.update(
                    {
                        "temperature_c": weather_day.temperature_c,
                        "precipitation_mm": weather_day.precipitation_mm,
                        "wind_speed_kph": weather_day.wind_speed_kph,
                        "weather_is_forecast": weather_day.is_forecast,
                    }
                )
            matching_events = [
                event_row
                for event_row in known_events
                if event_row.start_date <= target_date <= event_row.end_date
                and (
                    event_row.property_id == property_id
                    or (
                        event_row.property_id is None and event_row.market == property_record.market
                    )
                )
            ]
            features["event_count"] = len(matching_events)
            features["event_intensity"] = sum(event_row.intensity for event_row in matching_events)
            observations.append(
                DailyObservation(
                    property_id=property_id,
                    date=target_date,
                    occupancy=occupied_units / sellable,
                    demand=demand,
                    revenue=float(revenue[key]),
                    capacity_units=capacity,
                    sellable_units=sellable,
                    occupied_units=occupied_units,
                    demand_is_proxy=demand_signal is None,
                    features=features,
                )
            )

    if any(issue.severity is IssueSeverity.ERROR for issue in issues):
        raise DataValidationError(
            "Canonical projection failed data-quality checks",
            errors=[
                {
                    "code": issue.code,
                    "message": issue.message,
                    "property_id": issue.property_id,
                    "date": issue.date,
                }
                for issue in issues
                if issue.severity is IssueSeverity.ERROR
            ],
        )
    return tuple(observations), tuple(issues)
