# ADR 0002: Property-Day Is the Canonical Forecast Grain

- Status: Accepted
- Date: 2026-07-18

## Context

Reservations span nights, while inventory, calendar effects, weather, events, occupancy, and revenue are naturally evaluated by stay date. Model libraries also require one stable observation grain.

## Decision

Normalize to `(property_id, property-local stay_date)`. Expand stays over `[check_in, check_out)`. Capacity and inventory use the same grain. Preserve raw unit counts and quality flags, then derive bounded occupancy, demand proxy, and stay-date revenue targets.

## Consequences

- DST does not change night counts because expansion uses local dates.
- Multi-night revenue needs deterministic allocation.
- Portfolio forecasts aggregate from a consistent base grain.
- Booking-date forecasting is a separate future product and must not be mixed into this target definition.
