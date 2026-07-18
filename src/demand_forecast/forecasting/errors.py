"""Expected failures raised by optional forecasting adapters."""

from demand_forecast.domain.errors import ModelTrainingError


class OptionalDependencyError(ModelTrainingError):
    """A model adapter cannot run because its optional runtime is unavailable."""

    def __init__(self, dependency: str, *, extra: str | None = None) -> None:
        install_target = extra or dependency
        super().__init__(
            f"The {dependency!r} dependency is required for this model. "
            f"Install the project with the {install_target!r} dependency set."
        )
        self.dependency = dependency
        self.extra = install_target
