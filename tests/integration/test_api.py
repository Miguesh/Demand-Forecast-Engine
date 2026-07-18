from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from demand_forecast.api.main import create_app
from demand_forecast.application.dto import ModelMetadata
from demand_forecast.config import Settings
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.forecasting.seasonal_naive import SeasonalNaiveModel
from demand_forecast.infrastructure.artifacts import LocalModelArtifactRepository

API_KEY = "integration-test-key"


def _settings(artifact_dir: Path) -> Settings:
    return Settings(
        environment="test",
        artifact_dir=artifact_dir,
        api_key=API_KEY,
        log_json=False,
    )


def _store_occupancy_champion(artifact_dir: Path) -> date:
    start = date(2026, 1, 1)
    observations = tuple(
        DailyObservation(
            property_id="property-1",
            date=start + timedelta(days=index),
            occupancy=(index % 7 + 1) / 10,
            demand=float(index % 7 + 1),
            revenue=float((index % 7 + 1) * 100),
            capacity_units=10,
            sellable_units=10,
            occupied_units=index % 7 + 1,
        )
        for index in range(14)
    )
    model = SeasonalNaiveModel().fit(observations, ForecastTarget.OCCUPANCY)
    metadata = ModelMetadata(
        property_id="property-1",
        target=ForecastTarget.OCCUPANCY,
        model_name=model.name,
        model_version="v1",
        trained_at=datetime(2026, 2, 1, tzinfo=UTC),
        training_rows=len(observations),
        training_start=observations[0].date,
        training_end=observations[-1].date,
        interval_coverage=0.9,
        metrics={"mae": 0.1, "actual_mean": 0.4, "interval_coverage": 0.9},
        data_fingerprint="integration-data",
    )
    LocalModelArtifactRepository(artifact_dir).save(
        model,
        metadata,
        (0.05, 0.1, 0.15),
        promote=True,
    )
    return observations[-1].date + timedelta(days=1)


def test_liveness_does_not_depend_on_model_readiness(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path / "empty-artifacts"))

    with TestClient(app) as client:
        live = client.get("/health/live")
        ready = client.get("/health/ready")

    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert live.headers["X-Request-ID"]
    assert ready.status_code == 503
    assert ready.json()["status"] == "not_ready"
    assert ready.json()["reason"] == "no_champion_models"


def test_api_key_problem_details_readiness_and_forecast_endpoint(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifacts"
    forecast_start = _store_occupancy_champion(artifact_dir)
    app = create_app(_settings(artifact_dir))
    payload = {
        "property_id": "property-1",
        "forecast_start": forecast_start.isoformat(),
        "horizon_days": 3,
        "targets": ["occupancy"],
        "interval_coverage": 0.9,
    }

    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 200

        missing_key = client.post("/api/v1/forecasts", json=payload)
        wrong_key = client.post(
            "/api/v1/forecasts",
            json=payload,
            headers={"X-API-Key": "wrong-key"},
        )
        forecast = client.post(
            "/api/v1/forecasts",
            json=payload,
            headers={"X-API-Key": API_KEY},
        )
        models = client.get(
            "/api/v1/models/active",
            headers={"X-API-Key": API_KEY},
        )
        validation = client.post(
            "/api/v1/forecasts",
            json={**payload, "horizon_days": 0},
            headers={"X-API-Key": API_KEY, "X-Request-ID": "request-1234"},
        )
        missing_model = client.post(
            "/api/v1/forecasts",
            json={**payload, "property_id": "missing-property"},
            headers={"X-API-Key": API_KEY},
        )

    assert missing_key.status_code == 401
    assert wrong_key.status_code == 401

    assert forecast.status_code == 200
    body = forecast.json()
    assert body["property_id"] == "property-1"
    assert body["horizon_days"] == 3
    assert len(body["forecasts"]) == 1
    occupancy = body["forecasts"][0]
    assert occupancy["target"] == "occupancy"
    assert occupancy["unit"] == "ratio"
    assert occupancy["model_name"] == "seasonal_naive"
    assert occupancy["model_version"] == "v1"
    assert len(occupancy["points"]) == 3
    assert all(
        0 <= point["lower"] <= point["value"] <= point["upper"] <= 1
        for point in occupancy["points"]
    )

    assert models.status_code == 200
    assert len(models.json()["models"]) == 1
    assert models.json()["models"][0]["is_champion"] is True

    assert validation.status_code == 422
    assert validation.headers["content-type"].startswith("application/problem+json")
    problem = validation.json()
    assert problem["code"] == "request_validation_error"
    assert problem["request_id"] == "request-1234"
    assert validation.headers["X-Request-ID"] == "request-1234"
    assert problem["errors"]

    assert missing_model.status_code == 503
    assert missing_model.headers["content-type"].startswith("application/problem+json")
    assert missing_model.json()["code"] == "model_unavailable"
