from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from types import MappingProxyType

from demand_forecast.domain.enums import ForecastTarget


@dataclass(frozen=True, slots=True)
class FutureRow:
    property_id: str
    date: date
    features: Mapping[str, str | int | float | bool | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", MappingProxyType(dict(self.features)))


@dataclass(frozen=True, slots=True)
class PointPrediction:
    date: date
    value: float


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    property_id: str
    target: ForecastTarget
    model_name: str
    model_version: str
    trained_at: datetime
    training_rows: int
    training_start: date
    training_end: date
    interval_coverage: float
    metrics: Mapping[str, float]
    feature_names: tuple[str, ...] = ()
    data_fingerprint: str = ""
    demand_is_proxy: bool = True
    currency: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


@dataclass(frozen=True, slots=True)
class ModelSummary:
    property_id: str
    target: ForecastTarget
    model_name: str
    model_version: str
    trained_at: datetime
    is_champion: bool
    metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    champion: ModelMetadata
    candidate_metrics: Mapping[str, Mapping[str, float]]
    failed_candidates: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_metrics",
            MappingProxyType(
                {
                    key: MappingProxyType(dict(value))
                    for key, value in self.candidate_metrics.items()
                }
            ),
        )
        object.__setattr__(
            self, "failed_candidates", MappingProxyType(dict(self.failed_candidates))
        )
