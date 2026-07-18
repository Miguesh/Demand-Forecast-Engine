# ADR 0004: Explicit Occupancy, Demand-Proxy, and Revenue Semantics

- Status: Accepted
- Date: 2026-07-18

## Context

Reservations measure accepted bookings, not all customer demand. Occupancy and revenue also differ depending on whether the source supplies final stay/folio evidence. Treating all three outputs as reservation counts would create misleading metrics and model claims.

## Decision

- Occupancy is actual occupied unit-nights divided by sellable unit-nights. When actual stay evidence is unavailable, expose a named net-reserved occupancy proxy.
- Demand from snapshots is `observed_booking_demand_proxy` and is always disclosed with `demand_is_proxy=true`. With an event ledger it becomes accepted gross positive unit-night intent. It is called unconstrained demand only when rejected/unavailable attempts, searches, or inquiries are supplied.
- Revenue is settled net accommodation revenue by stay date. Snapshot reservation revenue is an explicitly named proxy and excludes unrelated charges.
- Zero-capacity dates are not zero-occupancy labels. Overbooking remains visible through raw counts and quality flags.

## Consequences

- API and model metadata must disclose proxy status and target units.
- Demand may exceed capacity; occupancy remains bounded.
- Revenue needs settlement/maturation policy and consistent currency.
- Additional behavioral sources can improve demand semantics without silently redefining existing model versions.
