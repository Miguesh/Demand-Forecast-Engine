# Canonical Data Contract

## Conventions

- Identifiers are non-empty strings and stable within a source.
- Timestamps are ISO 8601, timezone-aware, and normalized to UTC.
- Stay dates are ISO `YYYY-MM-DD` dates in the property's IANA timezone.
- A stay covers `[check_in, check_out)`; check-out never consumes inventory.
- Currency is an uppercase ISO-4217 code. A property-day cannot mix currencies.
- Counts are non-negative; reservation `units` is at least one.
- Unknown and zero are different. Missing fields remain null and are accompanied by quality metadata.
- Canonical schema changes are versioned. Additive optional fields are preferred.

## Snapshot inputs in the current increment

### Property

Required: `property_id`, `timezone`, `currency`, `capacity_units`.

Optional: accommodation type, bedrooms, bathrooms, maximum guests, latitude, longitude, market, and extensible attributes. Production sources should add `source_updated_at`, `effective_from`, and `effective_to` so property changes can be reconstructed.

### Reservation

Required: `reservation_id`, `property_id`, `booked_at`, `check_in`, `check_out`, `status`, `total_revenue`, `currency`, `units`.

Optional: guests, channel, source record identity/version, cancellation timestamp, update timestamp, and nightly rate breakdown.

Allowed statuses are `confirmed`, `completed`, `cancelled`, and `no_show`. `check_out` must be after `check_in`; `booked_at` cannot be after check-in under the current contract. Corrections that violate this rule are quarantined rather than silently shifted.

Snapshot identity is `(source, source_record_id)` when supplied, otherwise `reservation_id`. The newest valid `source_updated_at` wins. An identical import is a no-op. If source version/update metadata is absent, last-ingested wins and the lower audit quality is reported.

### Inventory day

Required: `property_id`, `date`, `capacity_units`, `sellable_units`.

`0 <= sellable_units <= capacity_units`. A missing row falls back to the property's capacity only when the ingestion policy explicitly permits it. Maintenance and owner blocks should become separate fields rather than being inferred from reservations.

### Calendar, event, and weather signals

- Holidays: date, name, geographic scope, and preferably `known_at`.
- Events: stable event ID, inclusive start/end dates, name, property or market scope, non-negative intensity, and preferably `known_at`.
- Weather: property/location, valid date, measurements, `is_forecast`, and preferably forecast `issued_at`.

Observed weather is not a valid substitute for a historical weather-forecast vintage during production-like backtesting.

## Reservation-to-property-day projection

For every accepted snapshot, expand one row per property-local date in `[check_in, check_out)` and attach `units`.

For each `(property_id, stay_date)`:

1. Resolve capacity and sellable units from `InventoryDay`; apply the documented fallback if absent.
2. `on_books_units` is the units in `confirmed` or `completed` snapshots.
3. `actual_occupied_units` uses completed/checked-in stay evidence when available. Without operational stay evidence, `on_books_units` is an occupancy proxy and must be labelled as such.
4. `observed_booking_demand_proxy` is the accepted reservation unit-night intent represented by the available snapshot, including cancelled/no-show records if the source retains them. Because overwritten itineraries and rejected requests are absent, this is not unconstrained demand.
5. Allocate accommodation revenue across stay nights using explicit nightly amounts when present; otherwise allocate evenly and deterministically. Only confirmed/completed revenue contributes to the current net-revenue proxy unless the source supplies settled folio/refund data.

Do not lose raw unit counts when overbooked. Record `capacity_overflow_units` and a quality flag. The bounded modeling field may use `min(on_books_units / sellable_units, 1)` only with that flag retained.

When sellable units are zero, occupancy is undefined. Mark the row `zero_sellable_capacity` and exclude it from occupancy training; do not teach the model that closure means zero demand.

## Canonical property-day targets

| Target | Production definition | Current snapshot fallback | Unit |
|---|---|---|---|
| Occupancy | actual occupied unit-nights / sellable unit-nights | net reserved occupancy proxy | ratio `[0,1]` |
| Demand | accepted gross positive unit-night intents; unconstrained only with rejected/search demand | observed booking demand proxy | unit-nights |
| Revenue | settled net accommodation revenue allocated by stay date | confirmed/completed reservation revenue proxy | property currency |

`DailyObservation.demand_is_proxy` must remain true for snapshot-derived demand. Training metadata and API metadata carry the same disclosure.

Revenue excludes taxes, deposits, commissions, ancillary charges, and cancellation fees unless they are modeled as separate named targets. Refunds and adjustments require a configurable label-maturation delay. Cross-currency aggregation requires a versioned point-in-time FX source and is outside the base contract.

## Forecast output contract

Each forecast identifies:

- property, target, model name/version, generation timestamp, and data cutoff;
- one point per property-local forecast date;
- point estimate, lower/upper bounds, and interval coverage;
- `confidence` in `[0,1]` plus named confidence components;
- target unit and whether occupancy/demand/revenue is a proxy;
- data and feature fingerprints when available.

Intervals satisfy `lower <= value <= upper`. Occupancy bounds stay within `[0,1]`; demand and revenue bounds are non-negative. Confidence is not the interval's probability of containing the observation.

## Data-quality outcomes

- **Reject batch:** unreadable schema, missing identity, unknown property/currency/timezone, or incompatible contract version.
- **Quarantine row:** invalid dates, units, money, status, or irreconcilable update ordering.
- **Accept with warning:** optional field missing, explicit inventory fallback, snapshot without update metadata, overbooking, or proxy target.

Every ingestion result reports accepted, rejected, deduplicated, and quarantined counts with stable reason codes. Raw source rows remain recoverable for audit.

## Required contract tests

1. A three-night stay creates exactly three property-day rows.
2. DST and leap-day stays expand by local dates, not elapsed UTC hours.
3. Re-importing an identical snapshot is idempotent.
4. The newest source version wins even when batches arrive out of order.
5. Nightly revenue allocations sum exactly to the reservation amount at the contract's monetary precision.
6. Cancelled/no-show nights do not count as occupancy, while retained accepted intent remains disclosed demand proxy.
7. Zero sellable capacity is not converted to zero occupancy.
8. Overbooking retains raw counts and produces a quality flag.
9. Unknown status, invalid currency/timezone, and checkout-before-checkin fail deterministically.
10. Forecast serialization preserves target units, interval coverage, model version, cutoff, and proxy disclosures.
