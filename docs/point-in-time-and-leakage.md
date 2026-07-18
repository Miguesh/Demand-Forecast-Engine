# Point-in-Time Safety and Leakage Rules

## The two-clock rule

Every value has two relevant times:

- **effective time:** when it describes the world, such as a stay date;
- **known time:** when the forecasting system could first have observed it.

A feature for forecast cutoff `T` is valid only when `known_at <= T`, regardless of its effective date. If a source lacks known-time history, it cannot be treated as point-in-time correct merely because it describes an earlier date.

## Snapshot limitation

The initial ingestion path accepts current reservation snapshots. This supports basic seasonal/calendar modeling and a practical product bootstrap, but it cannot faithfully reconstruct historical on-books position, booking pace, itinerary edits, or cancellation state at old forecast origins.

Until append-only history is available:

- retain each raw ingestion batch and its `ingested_at` time;
- never claim snapshot-derived backtests are fully point-in-time for booking-state features;
- disable historical pickup/pace features unless they can be built from batches captured before the tested origin;
- tag dataset/model metadata with `reservation_history_mode=snapshot`;
- prefer features whose historical availability is stable: calendar, finalized lags, static/effective-dated property data, and legitimate signal vintages.

## Feature availability rules

| Feature family | Rule at historical forecast origin |
|---|---|
| Calendar/weekday | Allowed; deterministically known |
| Holiday/event | Allowed only if announced/known by the origin, or explicitly tagged as an optimistic assumption |
| Property attributes | Use the version effective and known at the origin |
| Reservation on-books/pace | Reconstruct from events or pre-origin snapshots only |
| Lagged targets | Use dates whose labels were finalized before the origin |
| Rolling statistics | Trailing windows only; never centered or forward-filled from future values |
| Weather | Use the forecast vintage issued by the origin, not realized observations |
| Inventory | Use the inventory plan/version known at the origin; later closures are future information |
| Revenue | Apply the settlement/refund maturation delay |
| Aggregate encodings | Fit using the fold's training partition only |

Missing future covariates must follow an explicit strategy: provider forecast, training-compatible imputation, or model fallback. Silently substituting actual future values is forbidden.

## Dataset construction invariant

Every model row is keyed by:

```text
(property_id, target_date, forecast_cutoff, target, horizon)
```

The dataset builder records source cutoff, feature-code version, schema version, label-maturation rule, row counts, training range, and a deterministic fingerprint. A build with identical inputs/configuration must reproduce the same fingerprint.

## Evaluation protocol

- Use expanding or sliding rolling-origin folds; random train/test splitting is forbidden.
- Fit feature transforms, imputers, encoders, scalers, and models inside each fold.
- Keep a temporal calibration portion for interval residuals separate from the final evaluation portion.
- Compare every candidate with the seasonal-naive baseline on the same folds.
- Report MAE, RMSE, WAPE, and signed bias; do not rely on MAPE where zeros occur.
- Report interval empirical coverage, average width, and an interval score.
- Slice results by horizon, property/segment, weekday/season, and data sufficiency.
- Promotion requires minimum fold count, acceptable interval calibration, no material guardrail regression, and meaningful baseline improvement. A failed optional candidate does not invalidate a healthy baseline artifact.

Model selection and interval calibration must be nested within the evaluation design. Residuals from the final test fold cannot calibrate the artifact being evaluated on that fold.

## Target leakage controls

- Current/future reservation status cannot be used to reconstruct a historical cutoff.
- A cancellation timestamp after cutoff cannot alter the on-books state at cutoff.
- Actual realized weather cannot feed a historical forecast that would have used forecast weather.
- Portfolio/category means cannot include evaluation labels.
- Revenue adjustments posted after the label cutoff remain unknown.
- Features derived from the target must use strict prior-date windows and the configured maturation lag.
- Same-timestamp semantics are `known_at <= cutoff`; the cutoff precision and property timezone conversion are fixed in configuration.

## Mandatory leakage tests

1. Append a post-cutoff cancellation; an earlier feature matrix and forecast remain byte-equivalent.
2. Change evaluation-period labels; fitted transforms and training features remain unchanged.
3. Replace realized weather after origin; a vintage-correct historical dataset remains unchanged.
4. Add a property attribute version known after origin; the old version remains selected.
5. Assert every materialized feature's `known_at <= forecast_cutoff`.
6. Assert every lag's source date precedes its row's origin and is label-finalized.
7. Assert preprocessing is refitted per fold and never on concatenated train/test data.
8. Rebuild identical inputs twice and compare dataset fingerprints.
9. Verify interval calibration rows and evaluation rows do not overlap.
10. Snapshot-mode datasets trying to enable unsupported historical pace features fail with an actionable error.
