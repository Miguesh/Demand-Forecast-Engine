from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from demand_forecast.domain.enums import ReservationStatus


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class ReservationRecord(ContractModel):
    reservation_id: str = Field(min_length=1, max_length=200)
    property_id: str = Field(min_length=1, max_length=200)
    booked_at: datetime
    check_in: date
    check_out: date
    status: ReservationStatus
    total_revenue: Decimal = Field(ge=0, max_digits=18, decimal_places=4)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    units: int = Field(default=1, ge=1)
    guests: int | None = Field(default=None, ge=0)
    source_updated_at: datetime | None = None

    @field_validator("booked_at", "source_updated_at")
    @classmethod
    def timestamps_must_be_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("timestamp must include a UTC offset")
        return value

    @model_validator(mode="after")
    def validate_stay(self) -> ReservationRecord:
        if self.check_out <= self.check_in:
            raise ValueError("check_out must be after check_in")
        if self.booked_at.date() > self.check_in:
            raise ValueError("booked_at cannot be after check_in")
        return self


class PropertyRecord(ContractModel):
    property_id: str = Field(min_length=1, max_length=200)
    timezone: str
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    capacity_units: int = Field(default=1, ge=1)
    accommodation_type: str | None = None
    bedrooms: float | None = Field(default=None, ge=0)
    bathrooms: float | None = Field(default=None, ge=0)
    max_guests: int | None = Field(default=None, ge=1)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    market: str | None = None
    country_code: str = Field(default="US", pattern=r"^[A-Z]{2}$")
    subdivision: str | None = None

    @field_validator("timezone")
    @classmethod
    def timezone_must_be_iana(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("timezone must be a valid IANA timezone") from exc
        return value


class InventoryRecord(ContractModel):
    property_id: str = Field(min_length=1, max_length=200)
    date: date
    capacity_units: int = Field(ge=0)
    sellable_units: int = Field(ge=0)
    known_at: datetime | None = None

    @model_validator(mode="after")
    def validate_inventory(self) -> InventoryRecord:
        if self.sellable_units > self.capacity_units:
            raise ValueError("sellable_units cannot exceed capacity_units")
        if self.known_at is not None and self.known_at.tzinfo is None:
            raise ValueError("known_at must include a UTC offset")
        return self


class WeatherRecord(ContractModel):
    property_id: str = Field(min_length=1, max_length=200)
    date: date
    temperature_c: float | None = Field(default=None, ge=-100, le=100)
    precipitation_mm: float | None = Field(default=None, ge=0)
    wind_speed_kph: float | None = Field(default=None, ge=0)
    available_at: datetime
    is_forecast: bool = False

    @field_validator("available_at")
    @classmethod
    def timestamp_must_be_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("available_at must include a UTC offset")
        return value


class EventRecord(ContractModel):
    event_id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=300)
    start_date: date
    end_date: date
    announced_at: datetime
    market: str | None = None
    property_id: str | None = None
    intensity: float = Field(default=1.0, ge=0)

    @field_validator("announced_at")
    @classmethod
    def timestamp_must_be_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("announced_at must include a UTC offset")
        return value

    @model_validator(mode="after")
    def validate_dates(self) -> EventRecord:
        if self.end_date < self.start_date:
            raise ValueError("end_date cannot precede start_date")
        return self


class DemandSignalRecord(ContractModel):
    property_id: str = Field(min_length=1, max_length=200)
    date: date
    demand_units: float = Field(ge=0)
    available_at: datetime
    source: str = Field(min_length=1, max_length=100)

    @field_validator("available_at")
    @classmethod
    def timestamp_must_be_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("available_at must include a UTC offset")
        return value
