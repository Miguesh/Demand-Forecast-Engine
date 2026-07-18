class DemandForecastError(Exception):
    """Base exception for expected application failures."""


class DataValidationError(DemandForecastError):
    """Input data violates the canonical contract."""

    def __init__(self, message: str, *, errors: list[dict[str, object]] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or []


class ModelNotFoundError(DemandForecastError):
    """A requested trained model artifact does not exist."""


class ModelTrainingError(DemandForecastError):
    """No candidate model could be trained safely."""


class ForecastInputError(DemandForecastError):
    """Forecast inputs are invalid for the trained model."""
