# ADR 0003: Snapshot Ingestion Now, Append-Only Event Ledger Next

- Status: Accepted
- Date: 2026-07-18

## Context

Current integrations commonly provide reservation snapshots, which are enough to bootstrap normalized daily observations. Snapshots alone cannot reconstruct what was known at a historical forecast origin after cancellations, modifications, and overwrites.

## Decision

Support validated, idempotent snapshots in the initial product. Retain each raw batch immutably and record source identity/version, source update time, ingestion time, and data-quality results whenever available. Clearly mark snapshot-derived demand and point-in-time limitations.

Evolve additively to an append-only `ReservationEvent` ledger containing event/source identity, reservation/property identity, event type, occurred/source-updated/ingested timestamps, and the resulting itinerary/status/value payload. Build `ReservationState(as_of=cutoff)` and reservation nights as projections from that ledger.

## Migration plan

1. Preserve raw snapshot batches from day one.
2. Add event/version fields without changing source adapters' application-facing contract.
3. Emit synthetic snapshot-observed events for sources without native history, explicitly tagged as such.
4. Dual-run snapshot and event projections on recent cutoffs and reconcile counts/revenue.
5. Enable booking-pace and historical on-books features only after event projection acceptance tests pass.
6. Rebuild training data and register new models with `reservation_history_mode=event_ledger`.

## Consequences

- The first release remains usable with real-world feeds.
- Early backtests cannot claim fully historical booking-state fidelity.
- Immutable raw retention incurs storage cost but preserves migration and audit options.
- Event history later enables correct cancellation, modification, pickup, and demand-intent measures.
