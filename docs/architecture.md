# System Architecture

## Purpose

The Demand Forecast Engine predicts property-day occupancy, observed booking demand, and accommodation revenue with calibrated prediction intervals. It is designed as a product service: deterministic ingestion, point-in-time-safe training, interchangeable forecasting models, versioned artifacts, an HTTP API, and monitoring hooks.

## Dependency rule

The code follows Clean Architecture. Dependencies point inward only:

```text
interfaces (FastAPI, CLI)
        |
infrastructure (files, MLflow, model artifacts, metrics)
        |
application (use cases, DTOs, ports)
        |
domain (entities, target rules, invariants)
```

The domain is pure Python. It must not import FastAPI, pandas, scikit-learn, Prophet, XGBoost, MLflow, or persistence code. Application ports describe capabilities; infrastructure supplies implementations; the composition root wires them together.

## Package responsibilities

| Area | Responsibility | Must not own |
|---|---|---|
| `domain` | Property, reservation, inventory, daily observation, forecast, enums, invariants | I/O, data frames, model libraries |
| `application` | Train, compare, forecast, ingest orchestration; DTOs and ports | Framework-specific request objects or storage details |
| `ingestion` | Source adapters, schema validation, normalization, quality reporting | Target semantics or model selection policy |
| `features` | Deterministic point-in-time feature construction | Artifact persistence or HTTP concerns |
| `forecasting` | Baselines, Prophet, XGBoost, calibration, common model contract | API schemas and source ingestion |
| `evaluation` | Rolling-origin splits, metrics, candidate comparison, promotion evidence | Online request handling |
| `infrastructure` | File/database repositories, MLflow, artifact store, external providers | Domain policy |
| `monitoring` | Metrics/logging/drift adapters | Forecast business rules |
| `api` | Validation, authentication boundary, HTTP mapping, dependency wiring | Training algorithms |

## Core execution paths

### Ingestion and normalization

```text
source batch -> source schema validation -> canonical snapshots
             -> property-day projection -> data-quality report
```

The first production increment accepts reservation snapshots because they are the commonly available source. Every received raw batch should nevertheless be retained immutably with source and ingestion metadata. Append-only reservation events are the recommended evolution; see [ADR 0003](adr/0003-snapshot-ingestion-and-event-ledger-evolution.md).

### Training

```text
training specification
  -> point-in-time dataset
  -> rolling-origin folds
  -> baseline / Prophet / XGBoost candidates
  -> interval calibration
  -> comparison and promotion policy
  -> versioned artifact + metadata
```

A model artifact is incomplete without its target, property/segment, training window, feature names, interval coverage, dependency versions, data fingerprint, metrics, and whether demand is a proxy.

### Forecast serving

```text
validated request -> champion lookup -> as-of feature build
                  -> point forecast -> calibrated interval
                  -> confidence components -> response + metrics
```

Forecast responses identify `generated_at`, model name/version, target unit, requested interval coverage, and data cutoff. Model loading is cached behind the artifact repository port; readiness fails when required artifacts cannot be loaded.

## Primary application ports

- `ForecastModel`: fit and predict through one contract for every candidate.
- `ModelArtifactRepository`: save, load, list, readiness, and champion resolution.
- `ExperimentTracker`: log parameters, metrics, tags, and artifacts without coupling use cases to MLflow.
- `MetricsSink`: training, forecast latency, failures, and data-quality signals.
- `Clock`: deterministic timestamps in tests.
- Source/repository ports: isolate reservation, inventory, calendar, weather, and property storage.

New adapters must satisfy contract tests. A use case may coordinate multiple ports but must not branch on a concrete adapter type.

## Model policy

- A seasonal-naive model is the mandatory benchmark and operational fallback.
- Prophet and XGBoost are candidates, not assumed winners.
- Selection uses rolling-origin temporal backtesting and a documented metric hierarchy.
- Champions may differ by target, horizon, and property segment.
- Occupancy outputs are bounded to `[0, 1]`; demand and revenue are non-negative.
- Intervals are calibrated on data not used to fit the point model and must be ordered `lower <= point <= upper`.
- Confidence is an operational score, not a probability. Its components should include interval width/calibration, data sufficiency, horizon, missingness, and drift.

## Operational invariants

1. All instants are timezone-aware UTC; stay dates are property-local calendar dates.
2. Check-out is exclusive.
3. Input ingestion is idempotent for a stable source identity/version.
4. No feature may contain information first known after the forecast cutoff.
5. Data-quality failures are visible and never silently repaired when target meaning could change.
6. A forecast is traceable to source batch/data fingerprint, feature version, and model version.
7. Optional integrations fail closed for training/promotion and degrade explicitly for nonessential telemetry.

## Test boundaries

- Unit tests: domain invariants, projection rules, features, metrics, intervals.
- Contract tests: each source, repository, model, tracker, and metrics adapter.
- Temporal-leakage tests: future mutations cannot change an earlier dataset.
- Integration tests: ingestion-to-training and artifact-to-API paths.
- End-to-end smoke test: a deterministic synthetic dataset trains, promotes, loads, and serves all targets.
- Architecture test: inward layers cannot import outward frameworks.
