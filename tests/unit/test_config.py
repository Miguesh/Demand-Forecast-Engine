from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from demand_forecast.config import Settings


def test_production_requires_nonempty_api_key() -> None:
    with pytest.raises(ValidationError, match="DFE_API_KEY is required in production"):
        Settings(environment="production", _env_file=None)

    with pytest.raises(ValidationError, match="DFE_API_KEY is required in production"):
        Settings(environment="production", api_key="", _env_file=None)


def test_production_rejects_wildcard_cors_even_with_api_key() -> None:
    with pytest.raises(ValidationError, match="wildcard CORS origins"):
        Settings(
            environment="production",
            api_key="secret-value",
            cors_origins=["*"],
            _env_file=None,
        )


def test_valid_production_settings_keep_secret_and_create_artifact_dir(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "nested" / "artifacts"
    settings = Settings(
        environment="production",
        api_key="secret-value",
        cors_origins=["https://forecast.example.com"],
        artifact_dir=artifact_dir,
        _env_file=None,
    )

    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "secret-value"
    assert "secret-value" not in repr(settings)
    assert not artifact_dir.exists()
    settings.ensure_runtime_directories()
    assert artifact_dir.is_dir()


def test_empty_secret_object_normalizes_to_none_outside_production() -> None:
    settings = Settings(environment="test", api_key=SecretStr(""), _env_file=None)

    assert settings.api_key is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("port", 0),
        ("default_interval_coverage", 0.5),
        ("max_forecast_horizon_days", 0),
    ],
)
def test_numeric_runtime_guards(field: str, value: int | float) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"environment": "test", field: value})
