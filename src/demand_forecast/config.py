from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DFE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "test", "staging", "production"] = "development"
    service_name: str = "demand-forecast-engine"
    host: str = "0.0.0.0"  # noqa: S104 - container binding is intentional
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = True
    artifact_dir: Path = Path("artifacts")
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "demand-forecast-engine"
    mlflow_enabled: bool = False
    default_interval_coverage: float = Field(default=0.9, gt=0.5, lt=1)
    max_forecast_horizon_days: int = Field(default=365, ge=1, le=1095)
    cors_origins: list[str] = Field(default_factory=list)
    api_key: SecretStr | None = None

    @field_validator("api_key")
    @classmethod
    def empty_api_key_is_none(cls, value: str | SecretStr | None) -> str | SecretStr | None:
        if isinstance(value, SecretStr):
            return value if value.get_secret_value() else None
        return value or None

    @model_validator(mode="after")
    def validate_production_security(self) -> Settings:
        if self.environment == "production" and self.api_key is None:
            raise ValueError("DFE_API_KEY is required in production")
        if self.environment == "production" and "*" in self.cors_origins:
            raise ValueError("wildcard CORS origins are forbidden in production")
        return self

    def ensure_runtime_directories(self) -> None:
        self.artifact_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
