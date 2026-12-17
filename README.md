# Demand Forecast Engine

[![CI](https://github.com/Miguesh/Demand-Forecast-Engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Miguesh/Demand-Forecast-Engine/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A production-oriented forecasting platform for rental properties. It ingests reservation and contextual data, creates point-in-time-safe features, compares seasonal-naive, Prophet, and XGBoost models with rolling-origin backtests, registers a champion artifact, and serves bounded occupancy, demand, and revenue forecasts through FastAPI.

## What it produces

- Daily occupancy forecasts constrained to `[0, 1]`
- Daily demand forecasts in unit-nights
- Daily revenue forecasts in the property's currency
- Finite-sample conformal prediction intervals
- A documented operational confidence score with component values
- Versioned model, dataset, feature, and evaluation metadata

Demand is explicitly marked as a reservation-based proxy unless a separate demand-signal source is supplied. Reservations alone cannot reveal searches, rejected requests, or demand lost when inventory was unavailable.

## Architecture

```mermaid
flowchart LR
    Sources["Reservations, inventory, events, holidays, weather, properties"] --> Ingestion["Ingestion adapters and validation"]
    Ingestion --> Domain["Canonical property-day domain data"]
    Domain --> Features["Point-in-time feature pipeline"]
    Features --> Training["Rolling backtests and model comparison"]
    Training --> Registry["Versioned artifact store and MLflow"]
    Registry --> API["FastAPI forecast service"]
    API --> Monitoring["Logs, metrics, drift and calibration hooks"]
```

Dependencies point inward: domain → application ports/use cases → infrastructure/model adapters → API and CLI. See [architecture](docs/architecture.md), [data contract](docs/data-contract.md), and [leakage rules](docs/point-in-time-and-leakage.md).

## Quick start

Python 3.12 or 3.13 is required. Python 3.12 is used by the production image.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Generate deterministic example sources and normalize them:

```powershell
python examples\generate_sample_data.py

demand-forecast ingest `
  --reservations data\raw\sample\reservations.csv `
  --properties data\raw\sample\properties.csv `
  --inventory data\raw\sample\inventory.csv `
  --weather data\raw\sample\weather.csv `
  --events data\raw\sample\events.csv `
  --demand-signals data\raw\sample\demand_signals.csv `
  --as-of 2027-01-01T00:00:00Z `
  --output data\processed\sample.parquet
```

Run temporal backtests, compare candidates, train each target, and promote the winners:

```powershell
demand-forecast train `
  --data data\processed\sample.parquet `
  --property-id city-loft `
  --targets occupancy demand revenue `
  --models seasonal_naive prophet xgboost `
  --artifacts artifacts
```

For the fastest smoke test, use `--models seasonal_naive`. The baseline remains mandatory even when a subset is requested because every advanced model must earn promotion.

Start the API:

```powershell
$env:DFE_ENVIRONMENT = "development"
$env:DFE_ARTIFACT_DIR = "artifacts"
python -m uvicorn demand_forecast.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`, or request a target whose champion has all required future covariates:

```json
POST /api/v1/forecasts
{
  "property_id": "city-loft",
  "forecast_start": "2026-02-25",
  "horizon_days": 7,
  "targets": ["occupancy"],
  "interval_coverage": 0.9,
  "future_features": []
}
```

## Source contracts

The file adapters accept CSV or Parquet. Required reservation fields are:

`reservation_id`, `property_id`, `booked_at`, `check_in`, `check_out`, `status`, `total_revenue`, and `currency`.

Timestamps must include a UTC offset; stay dates are property-local dates; checkout is exclusive. Properties require an IANA timezone and ISO-4217 currency code. Optional inventory, weather, event, and demand sources retain `known_at`, `available_at`, or `announced_at` timestamps so historical cutoffs cannot see future information.

The canonical grain is one property and stay date. Zero-sellable-inventory rows are excluded as not applicable. Overbooking is reported as a data-quality error and is never silently clipped.

## Training and evaluation

- Expanding-window rolling-origin validation; random splits are not used
- Identical folds for all candidates
- Occupancy selects primarily on MAE; demand and revenue on WAPE
- Advanced candidates must materially beat the seasonal-naive baseline without an unacceptable RMSE regression
- Failed optional candidates are isolated and reported; the baseline remains operational
- Out-of-fold residuals calibrate intervals
- MLflow is lazy and configurable, so local file tracking requires no external key

Model training is intentionally an offline CLI/application use case. The inference API does not expose unauthenticated, CPU-intensive training or file-upload endpoints.

## API and operations

Business endpoints:

- `POST /api/v1/forecasts`
- `POST /api/v1/forecasts/batch`
- `GET /api/v1/models/active`

Operational endpoints:

- `GET /health/live`
- `GET /health/ready`
- `GET /version`
- `GET /metrics`

Errors use RFC 9457-style Problem Details and include a request ID. Production mode requires `DFE_API_KEY`, supplied by clients as `X-API-Key`. Logs avoid raw reservation payloads and property IDs; Prometheus labels are deliberately low-cardinality.

See [operations](docs/operations.md) for Docker, Compose, MLflow, rollback, security settings, and incident procedures.

## Quality gates

```powershell
ruff format --check .
ruff check .
mypy src
pytest
docker compose config --quiet
docker build -t demand-forecast-engine:local .
```

CI runs formatting, linting, strict type checks, tests with branch coverage, package builds, a non-root image assertion, and a read-only/capability-dropped container smoke test.

## External configuration left for deployment

No external API keys are needed for the test suite or local sample workflow. A real deployment must finally provide:

- A strong `DFE_API_KEY` or replace the API-key adapter with the organization's identity provider
- Durable artifact storage or an MLflow tracking/registry deployment
- Weather and events provider credentials if those adapters are selected
- Production data-source credentials and an append-only reservation history
- Alerting/export destinations for metrics, logs, drift, and forecast-versus-actual results

All such systems sit behind application ports so credentials and providers can be changed without altering the forecasting domain.

## License and example data

The original code, documentation, and synthetic example generator are available under the
[MIT License](LICENSE). Dependencies retain their own licenses. The quick start generates its
own example data locally. Reservation records and data from external providers are governed by
the terms of their respective sources.
