from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from types import MappingProxyType

from demand_forecast.domain.enums import ForecastTarget, ReservationStatus


@dataclass(frozen=True, slots=True)
class Property:
    property_id: str
    timezone: str
    currency: str
    capacity_units: int = 1
    accommodation_type: str | None = None
    bedrooms: float | None = None
    bathrooms: float | None = None
    max_guests: int | None = None
    latitude: float | None = None
    longitude: float | None = None
    market: str | None = None
    attributes: Mapping[str, str | int | float | bool | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.property_id.strip():
            raise ValueError("property_id cannot be blank")
        if self.capacity_units < 1:
            raise ValueError("capacity_units must be at least 1")
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))


@dataclass(frozen=True, slots=True)
class Reservation:
    reservation_id: str
    property_id: str
    booked_at: datetime
    check_in: date
    check_out: date
    status: ReservationStatus
    total_revenue: float
    currency: str
    units: int = 1
    guests: int | None = None

    def __post_init__(self) -> None:
        if self.check_out <= self.check_in:
            raise ValueError("check_out must be after check_in")
        if self.units < 1:
            raise ValueError("units must be at least 1")
        if self.total_revenue < 0:
            raise ValueError("total_revenue cannot be negative")
        if self.booked_at.date() > self.check_in:
            raise ValueError("booked_at cannot be after check_in")


@dataclass(frozen=True, slots=True)
class InventoryDay:
    property_id: str
    date: date
    capacity_units: int
    sellable_units: int

    def __post_init__(self) -> None:
        if self.capacity_units < 0 or self.sellable_units < 0:
            raise ValueError("inventory units cannot be negative")
        if self.sellable_units > self.capacity_units:
            raise ValueError("sellable_units cannot exceed capacity_units")


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    name: str
    start_date: date
    end_date: date
    market: str | None = None
    property_id: str | None = None
    intensity: float = 1.0

    def __post_init__(self) -> None:
        if self.end_date < self.start_date:
            raise ValueError("event end_date cannot precede start_date")
        if self.intensity < 0:
            raise ValueError("event intensity cannot be negative")


@dataclass(frozen=True, slots=True)
class WeatherObservation:
    property_id: str
    date: date
    temperature_c: float | None = None
    precipitation_mm: float | None = None
    wind_speed_kph: float | None = None
    is_forecast: bool = False


@dataclass(frozen=True, slots=True)
class DailyObservation:
    property_id: str
    date: date
    occupancy: float
    demand: float
    revenue: float
    capacity_units: int
    sellable_units: int
    occupied_units: int
    demand_is_proxy: bool = True
    features: Mapping[str, str | int | float | bool | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 <= self.occupancy <= 1:
            raise ValueError("occupancy must be between 0 and 1")
        if (
            min(
                self.demand,
                self.revenue,
                self.capacity_units,
                self.sellable_units,
                self.occupied_units,
            )
            < 0
        ):
            raise ValueError("daily observation values cannot be negative")
        if self.sellable_units > self.capacity_units:
            raise ValueError("sellable_units cannot exceed capacity_units")
        object.__setattr__(self, "features", MappingProxyType(dict(self.features)))


@dataclass(frozen=True, slots=True)
class ForecastPoint:
    date: date
    value: float
    lower: float
    upper: float
    confidence: float
    confidence_components: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.lower <= self.value <= self.upper:
            raise ValueError("forecast point must satisfy lower <= value <= upper")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        object.__setattr__(
            self,
            "confidence_components",
            MappingProxyType(dict(self.confidence_components)),
        )


@dataclass(frozen=True, slots=True)
class Forecast:
    property_id: str
    target: ForecastTarget
    model_name: str
    model_version: str
    generated_at: datetime
    interval_coverage: float
    points: tuple[ForecastPoint, ...]
    metadata: Mapping[str, str | int | float | bool | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 < self.interval_coverage < 1:
            raise ValueError("interval_coverage must be between 0 and 1")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
