from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from demand_forecast.domain.entities import DailyObservation
from demand_forecast.ingestion.contracts import (
    DemandSignalRecord,
    EventRecord,
    InventoryRecord,
    PropertyRecord,
    ReservationRecord,
    WeatherRecord,
)
from demand_forecast.ingestion.normalizer import normalize_property_days
from demand_forecast.ingestion.quality import DataQualityReport
from demand_forecast.ingestion.readers import parse_records, read_table


@dataclass(frozen=True, slots=True)
class CanonicalDataset:
    observations: tuple[DailyObservation, ...]
    quality: DataQualityReport

    @property
    def fingerprint(self) -> str:
        def canonical_features(
            values: Mapping[str, str | int | float | bool | None],
        ) -> dict[str, str | float | bool | None]:
            normalized: dict[str, str | float | bool | None] = {}
            for key, value in sorted(values.items()):
                if value is None or isinstance(value, (str, bool)):
                    normalized[key] = value
                else:
                    normalized[key] = float(value)
            return normalized

        payload = [
            {
                "property_id": item.property_id,
                "date": item.date.isoformat(),
                "occupancy": float(item.occupancy),
                "demand": float(item.demand),
                "revenue": float(item.revenue),
                "capacity_units": int(item.capacity_units),
                "sellable_units": int(item.sellable_units),
                "occupied_units": int(item.occupied_units),
                "demand_is_proxy": bool(item.demand_is_proxy),
                "features": canonical_features(item.features),
            }
            for item in sorted(self.observations, key=lambda row: (row.property_id, row.date))
        ]
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_frame(self) -> pd.DataFrame:
        required_columns = [
            "property_id",
            "date",
            "occupancy",
            "demand",
            "revenue",
            "capacity_units",
            "sellable_units",
            "occupied_units",
            "demand_is_proxy",
        ]
        rows: list[dict[str, object]] = []
        for item in self.observations:
            row: dict[str, object] = {
                "property_id": item.property_id,
                "date": item.date,
                "occupancy": item.occupancy,
                "demand": item.demand,
                "revenue": item.revenue,
                "capacity_units": item.capacity_units,
                "sellable_units": item.sellable_units,
                "occupied_units": item.occupied_units,
                "demand_is_proxy": item.demand_is_proxy,
            }
            row.update(item.features)
            rows.append(row)
        if not rows:
            return pd.DataFrame(columns=required_columns)
        return pd.DataFrame(rows).sort_values(["property_id", "date"], ignore_index=True)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> CanonicalDataset:
        required = {
            "property_id",
            "date",
            "occupancy",
            "demand",
            "revenue",
            "capacity_units",
            "sellable_units",
            "occupied_units",
            "demand_is_proxy",
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            from demand_forecast.domain.errors import DataValidationError

            raise DataValidationError(
                f"canonical dataset is missing required columns: {', '.join(missing)}"
            )
        feature_columns = [column for column in frame.columns if column not in required]
        raw_rows = frame.astype(object).to_dict(orient="records")
        observations = tuple(
            DailyObservation(
                property_id=str(row["property_id"]),
                date=pd.Timestamp(cast(Any, row["date"])).date(),
                occupancy=float(cast(Any, row["occupancy"])),
                demand=float(cast(Any, row["demand"])),
                revenue=float(cast(Any, row["revenue"])),
                capacity_units=int(cast(Any, row["capacity_units"])),
                sellable_units=int(cast(Any, row["sellable_units"])),
                occupied_units=int(cast(Any, row["occupied_units"])),
                demand_is_proxy=bool(row["demand_is_proxy"]),
                features={column: row[column] for column in feature_columns},
            )
            for raw_row in raw_rows
            for row in (
                {
                    key: None if value is None or bool(pd.isna(value)) else value
                    for key, value in raw_row.items()
                },
            )
        )
        return cls(observations=observations, quality=DataQualityReport())


class IngestionPipeline:
    def run(
        self,
        *,
        reservations: tuple[ReservationRecord, ...],
        properties: tuple[PropertyRecord, ...],
        inventory: tuple[InventoryRecord, ...] = (),
        weather: tuple[WeatherRecord, ...] = (),
        events: tuple[EventRecord, ...] = (),
        demand_signals: tuple[DemandSignalRecord, ...] = (),
        start_date: date | None = None,
        end_date: date | None = None,
        as_of: datetime | None = None,
    ) -> CanonicalDataset:
        observations, issues = normalize_property_days(
            reservations,
            properties,
            inventory=inventory,
            weather=weather,
            events=events,
            demand_signals=demand_signals,
            start_date=start_date,
            end_date=end_date,
            as_of=as_of,
        )
        return CanonicalDataset(observations=observations, quality=DataQualityReport(issues))

    def from_paths(
        self,
        *,
        reservations_path: Path,
        properties_path: Path,
        inventory_path: Path | None = None,
        weather_path: Path | None = None,
        events_path: Path | None = None,
        demand_signals_path: Path | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        as_of: datetime | None = None,
    ) -> CanonicalDataset:
        reservations = parse_records(
            read_table(reservations_path), ReservationRecord, source="reservations"
        )
        properties = parse_records(read_table(properties_path), PropertyRecord, source="properties")
        inventory = (
            parse_records(read_table(inventory_path), InventoryRecord, source="inventory")
            if inventory_path
            else ()
        )
        weather = (
            parse_records(read_table(weather_path), WeatherRecord, source="weather")
            if weather_path
            else ()
        )
        events = (
            parse_records(read_table(events_path), EventRecord, source="events")
            if events_path
            else ()
        )
        demand_signals = (
            parse_records(
                read_table(demand_signals_path), DemandSignalRecord, source="demand_signals"
            )
            if demand_signals_path
            else ()
        )
        return self.run(
            reservations=reservations,
            properties=properties,
            inventory=inventory,
            weather=weather,
            events=events,
            demand_signals=demand_signals,
            start_date=start_date,
            end_date=end_date,
            as_of=as_of,
        )
