from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum


class FeatureAvailability(StrEnum):
    KNOWN_FUTURE = "known_future"
    FORECAST_FUTURE = "forecast_future"
    HISTORICAL_ONLY = "historical_only"
    STATIC_AS_OF = "static_as_of"


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    name: str
    availability: FeatureAvailability
    required: bool = False


@dataclass(frozen=True, slots=True)
class FeatureContract:
    version: str
    features: tuple[FeatureSpec, ...]
    entity_column: str = "property_id"
    date_column: str = "date"
    frequency: str = "D"

    @property
    def fingerprint(self) -> str:
        payload = {
            "version": self.version,
            "entity_column": self.entity_column,
            "date_column": self.date_column,
            "frequency": self.frequency,
            "features": [
                {
                    "name": item.name,
                    "availability": item.availability.value,
                    "required": item.required,
                }
                for item in self.features
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


DEFAULT_FEATURE_CONTRACT = FeatureContract(
    version="1.0.0",
    features=(
        FeatureSpec("day_of_week", FeatureAvailability.KNOWN_FUTURE, True),
        FeatureSpec("month", FeatureAvailability.KNOWN_FUTURE, True),
        FeatureSpec("is_weekend", FeatureAvailability.KNOWN_FUTURE, True),
        FeatureSpec("is_holiday", FeatureAvailability.KNOWN_FUTURE),
        FeatureSpec("event_count", FeatureAvailability.KNOWN_FUTURE),
        FeatureSpec("event_intensity", FeatureAvailability.KNOWN_FUTURE),
        FeatureSpec("temperature_c", FeatureAvailability.FORECAST_FUTURE),
        FeatureSpec("precipitation_mm", FeatureAvailability.FORECAST_FUTURE),
        FeatureSpec("wind_speed_kph", FeatureAvailability.FORECAST_FUTURE),
        FeatureSpec("capacity_units", FeatureAvailability.STATIC_AS_OF),
        FeatureSpec("bedrooms", FeatureAvailability.STATIC_AS_OF),
        FeatureSpec("bathrooms", FeatureAvailability.STATIC_AS_OF),
        FeatureSpec("max_guests", FeatureAvailability.STATIC_AS_OF),
        FeatureSpec("target_lag_7", FeatureAvailability.HISTORICAL_ONLY),
        FeatureSpec("target_rolling_mean_7", FeatureAvailability.HISTORICAL_ONLY),
    ),
)
