# ADR 0001: Clean Architecture Boundaries

- Status: Accepted
- Date: 2026-07-18

## Context

The product combines source ingestion, forecasting libraries, experiment tracking, artifact persistence, HTTP serving, and monitoring. Those technologies have different release cycles and must remain replaceable and independently testable.

## Decision

Adopt inward-only dependencies: domain, application, infrastructure/adapters, then interfaces. Define model, artifact, tracking, clock, source, and metrics capabilities as application ports. Keep domain objects framework-free. Wire concrete implementations only in a composition root.

## Consequences

- Prophet, XGBoost, MLflow, storage, and API technology can be replaced without changing target semantics.
- Tests can run against in-memory adapters and deterministic clocks.
- DTO mapping and some additional interfaces are required.
- Architecture tests will reject outward imports from domain/application layers.
