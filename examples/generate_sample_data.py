"""Generate deterministic source data for an end-to-end local smoke test."""

from __future__ import annotations

import argparse
import csv
import math
import random
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iso_timestamp(value: date, *, hour: int = 12) -> str:
    return datetime.combine(value, time(hour), tzinfo=UTC).isoformat().replace("+00:00", "Z")


def generate(output_dir: Path, *, start: date, days: int, seed: int) -> None:
    random_generator = random.Random(seed)  # noqa: S311 - deterministic sample data only
    properties = [
        {
            "property_id": "city-loft",
            "timezone": "America/New_York",
            "currency": "USD",
            "capacity_units": 3,
            "accommodation_type": "apartment",
            "bedrooms": 2,
            "bathrooms": 1,
            "max_guests": 5,
            "latitude": 40.7128,
            "longitude": -74.006,
            "market": "new-york",
            "country_code": "US",
            "subdivision": "NY",
        },
        {
            "property_id": "beach-house",
            "timezone": "America/New_York",
            "currency": "USD",
            "capacity_units": 2,
            "accommodation_type": "house",
            "bedrooms": 3,
            "bathrooms": 2,
            "max_guests": 8,
            "latitude": 25.7617,
            "longitude": -80.1918,
            "market": "miami",
            "country_code": "US",
            "subdivision": "FL",
        },
    ]
    inventory: list[dict[str, Any]] = []
    reservations: list[dict[str, Any]] = []
    weather: list[dict[str, Any]] = []
    demand_signals: list[dict[str, Any]] = []
    reservation_number = 0
    for offset in range(days):
        stay_date = start + timedelta(days=offset)
        for property_row in properties:
            property_id = str(property_row["property_id"])
            capacity = int(property_row["capacity_units"])
            market_lift = 0.08 if property_id == "beach-house" else 0.0
            seasonal = 0.18 * math.sin(2 * math.pi * stay_date.timetuple().tm_yday / 365.25)
            weekend = 0.16 if stay_date.weekday() >= 4 else 0.0
            probability = min(0.94, max(0.12, 0.48 + market_lift + seasonal + weekend))
            latent_demand = sum(
                random_generator.random() < probability + 0.08 for _ in range(capacity + 1)
            )
            occupied = min(capacity, latent_demand)
            inventory.append(
                {
                    "property_id": property_id,
                    "date": stay_date.isoformat(),
                    "capacity_units": capacity,
                    "sellable_units": capacity,
                    "known_at": iso_timestamp(stay_date - timedelta(days=180)),
                }
            )
            demand_signals.append(
                {
                    "property_id": property_id,
                    "date": stay_date.isoformat(),
                    "demand_units": latent_demand,
                    "available_at": iso_timestamp(stay_date + timedelta(days=1)),
                    "source": "synthetic_booking_requests",
                }
            )
            temperature = 19 + 9 * math.sin(
                2 * math.pi * (stay_date.timetuple().tm_yday - 80) / 365.25
            )
            if property_id == "beach-house":
                temperature += 6
            weather.append(
                {
                    "property_id": property_id,
                    "date": stay_date.isoformat(),
                    "temperature_c": round(temperature + random_generator.gauss(0, 2), 2),
                    "precipitation_mm": round(max(0, random_generator.gauss(2.5, 4)), 2),
                    "wind_speed_kph": round(max(0, random_generator.gauss(14, 5)), 2),
                    "available_at": iso_timestamp(stay_date - timedelta(days=7)),
                    "is_forecast": True,
                }
            )
            for _unit in range(occupied):
                reservation_number += 1
                lead_time = random_generator.randint(2, 60)
                adr = (
                    120 + 35 * weekend + 25 * seasonal + (45 if property_id == "beach-house" else 0)
                )
                reservations.append(
                    {
                        "reservation_id": f"sample-{reservation_number:06d}",
                        "property_id": property_id,
                        "booked_at": iso_timestamp(stay_date - timedelta(days=lead_time), hour=15),
                        "check_in": stay_date.isoformat(),
                        "check_out": (stay_date + timedelta(days=1)).isoformat(),
                        "status": "completed",
                        "total_revenue": round(max(50, adr + random_generator.gauss(0, 12)), 2),
                        "currency": "USD",
                        "units": 1,
                        "guests": random_generator.randint(1, int(property_row["max_guests"])),
                        "source_updated_at": iso_timestamp(stay_date + timedelta(days=1)),
                    }
                )

    event_start = start + timedelta(days=90)
    events = [
        {
            "event_id": "ny-festival",
            "name": "Synthetic City Festival",
            "start_date": event_start.isoformat(),
            "end_date": (event_start + timedelta(days=3)).isoformat(),
            "announced_at": iso_timestamp(event_start - timedelta(days=120)),
            "market": "new-york",
            "property_id": "",
            "intensity": 1.5,
        },
        {
            "event_id": "miami-week",
            "name": "Synthetic Miami Week",
            "start_date": (event_start + timedelta(days=120)).isoformat(),
            "end_date": (event_start + timedelta(days=126)).isoformat(),
            "announced_at": iso_timestamp(event_start),
            "market": "miami",
            "property_id": "",
            "intensity": 2.0,
        },
    ]
    write_csv(output_dir / "properties.csv", properties)
    write_csv(output_dir / "inventory.csv", inventory)
    write_csv(output_dir / "reservations.csv", reservations)
    write_csv(output_dir / "weather.csv", weather)
    write_csv(output_dir / "events.csv", events)
    write_csv(output_dir / "demand_signals.csv", demand_signals)
    print(
        f"Generated {len(reservations)} reservations and {days} days for "
        f"{len(properties)} properties in {output_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/sample"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--days", type=int, default=420)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.days < 60:
        parser.error("--days must be at least 60")
    generate(args.output_dir, start=args.start, days=args.days, seed=args.seed)


if __name__ == "__main__":
    main()
