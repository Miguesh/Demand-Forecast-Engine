from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from demand_forecast.application.services.forecast import ForecastService
from demand_forecast.config import Settings
from demand_forecast.infrastructure.artifacts import LocalModelArtifactRepository
from demand_forecast.monitoring.metrics import PrometheusMetrics


@dataclass(slots=True)
class ServiceContainer:
    settings: Settings
    repository: LocalModelArtifactRepository
    forecast_service: ForecastService
    metrics: PrometheusMetrics
    started_at: datetime
