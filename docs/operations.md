# Operations guide

This guide covers local service operation, container deployment, health semantics, and the
first-response runbooks for the Demand Forecast Engine. The API is an inference service;
training, evaluation, and model promotion should run as separate jobs through the
`demand-forecast` command.

## Runtime contract

The supported runtime is Python 3.12. The container listens on port `8000`, stores model
artifacts below `/app/artifacts`, and runs one Uvicorn worker. Scale horizontally instead of
increasing the worker count because each worker loads its own forecasting models.

The service exposes these operational routes:

| Route | Purpose | Dependency behavior |
| --- | --- | --- |
| `GET /health/live` | Process liveness | Never calls external services |
| `GET /health/ready` | Ability to serve forecasts | Checks the active model and required stores |
| `GET /metrics` | Prometheus metrics | Intended for an internal network only |
| `GET /version` | Build and source version | Does not expose secrets or filesystem paths |

Liveness returning `200` means the process is responsive. Readiness returns `200` only when
the service can accept forecast traffic and `503` when a required component is unavailable.
A noncritical integration such as telemetry or the MLflow registry becoming unavailable after
a model is loaded should be reported as degraded without taking a healthy serving instance out
of rotation.

## Local Python setup

From PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
python -m uvicorn demand_forecast.api.main:app --host 127.0.0.1 --port 8000
```

Run the same checks used by continuous integration before publishing changes:

```powershell
ruff format --check .
ruff check .
mypy src
pytest
python -m build
```

Tests must use deterministic local fixtures and fake external providers. Weather, event, cloud
storage, and production MLflow credentials are not required for the test suite.

## Container operation

Build and start the API:

```powershell
docker compose build api
docker compose up --detach api
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health/live
Invoke-RestMethod http://127.0.0.1:8000/health/ready
```

View structured logs and stop the stack gracefully:

```powershell
docker compose logs --follow api
docker compose down
```

Compose binds API and MLflow ports to loopback by default. Put a TLS-terminating reverse proxy
or ingress in front of the API for any remote deployment. Do not change the binding to a public
interface until authentication, trusted proxy configuration, request-size limits, and network
policy are in place.

The API container uses a non-root user, a read-only root filesystem, a writable `/tmp`, all
Linux capabilities dropped, and `no-new-privileges`. Model artifacts and local MLflow runs are
named volumes. For a production orchestrator, mount `/app/artifacts` from durable storage or
load an immutable registered-model version during startup.

## Optional local MLflow server

The default development configuration writes MLflow data to a local container volume. To run
the optional tracking-server profile instead, set the tracking URI and enable MLflow before
starting Compose:

```powershell
$env:DFE_MLFLOW_ENABLED = "true"
$env:DFE_MLFLOW_TRACKING_URI = "http://mlflow:5000"
docker compose --profile tracking up --detach --build
Invoke-RestMethod http://127.0.0.1:5000/health
```

The bundled MLflow service is for local development. Its SQLite backend, loopback publishing,
and named volumes are not a production tracking architecture. Production should use an
authenticated MLflow deployment with a transactional backend store and durable object storage.

## Configuration and secrets

Configuration uses environment variables with the `DFE_` prefix. `.env.example` documents
safe development defaults; `.env` is ignored by Git. Important settings include:

- `DFE_ENVIRONMENT`: `development`, `test`, or `production`.
- `DFE_ARTIFACT_DIR`: model artifact directory; `/app/artifacts` in the image.
- `DFE_MLFLOW_ENABLED`: enables MLflow tracking and registry integration.
- `DFE_MLFLOW_TRACKING_URI`: file URI or tracking-server URL.
- `DFE_DEFAULT_INTERVAL_COVERAGE`: default prediction interval coverage.
- `DFE_MAX_FORECAST_HORIZON_DAYS`: maximum accepted forecast horizon.
- `DFE_CORS_ORIGINS`: JSON array of explicitly allowed browser origins.
- `DFE_API_KEY`: API credential when API-key authentication is enabled.

Never place a real API key, database URL with credentials, cloud token, or MLflow credential in
the image, Compose file, GitHub Actions workflow, `.env.example`, model manifest, or logs. Supply
production secrets through the deployment platform's secret manager. Rotate a potentially
exposed credential before redeploying.

Before the first production deployment, provide and validate:

1. The promoted model artifact or registered-model alias.
2. Durable artifact and canonical-data storage.
3. Authentication credentials and an explicit CORS/trusted-host policy.
4. Credentials for selected weather or event providers.
5. TLS, ingress limits, network policy, and observability destinations.

## Logging and metrics

Production logs should be JSON and include UTC timestamp, severity, environment, service
version, request ID, trace ID, canonical route, response status, duration, model version,
property count, and horizon. Do not log API keys, reservation records, request bodies, raw
property identifiers, or complete external-provider responses.

Prometheus labels must remain low-cardinality. Route templates, status classes, target names,
and bounded horizon buckets are safe labels. Property IDs, request IDs, dates, arbitrary model
run IDs, and exception messages are not. Drift, forecast-versus-actual error, bias, and interval
coverage should be computed by scheduled monitoring jobs once actuals arrive.

At minimum, alert on sustained readiness failure, elevated `5xx` rate, request latency above the
agreed service-level objective, model age beyond policy, stale feature data, excessive fallback
usage, and interval coverage below its calibrated threshold.

## Incident runbooks

### API is live but not ready

1. Inspect `GET /health/ready` and note failing component codes.
2. Inspect recent API logs using the request or trace ID, without copying sensitive payloads.
3. Confirm the configured artifact path or MLflow model alias exists and is readable.
4. Verify the model manifest, checksum, feature-schema version, and training cutoff.
5. Check required feature/property storage independently.
6. Roll back to the last validated model version if the newly promoted artifact is incompatible.

Do not bypass readiness or force traffic to an instance with no validated model.

### MLflow is unavailable

An instance with an already loaded model may continue serving in degraded mode. Pause model
refresh and promotion, restore MLflow, and verify its backend and artifact stores before
resuming. A new instance that cannot obtain its required artifact must remain unready.

### External feature provider is unavailable

Confirm whether the active model declares the provider required or supports a documented
fallback such as cached forecasts or climatology. Monitor fallback counts and confidence
degradation. If there is no validated fallback, keep the service unready rather than silently
substituting values.

### Model rollback

Move the production alias to the previously validated version in MLflow, verify its signature
and feature schema, and perform a rolling restart or atomic model refresh. Confirm readiness,
run a known forecast smoke case, and record the reason and affected forecast window. Never
delete the failed artifact during the incident; retain it for diagnosis.

### Graceful shutdown

The container has a 30-second stop grace period. On termination the API should first become
unready, stop accepting new forecasts, allow in-flight work to complete, flush bounded
telemetry, and then exit. If shutdown exceeds the grace period, investigate stuck provider
calls or unbounded model inference before increasing the timeout.

## Continuous integration

The GitHub Actions workflow uses Python 3.12 and enforces formatting, linting, strict typing,
pytest coverage, package construction, and a Docker build. The container job additionally
checks the configured non-root user and starts the image with a read-only filesystem, dropped
capabilities, and `no-new-privileges` before probing liveness.

Full temporal backtests, load tests, vulnerability scanning, image signing, and publication
should be added as protected scheduled or release workflows once production registries and
service-level objectives are selected. No pull-request workflow should require an external API
key or mutate a production MLflow registry.
