"""Finite-sample conformal intervals and transparent confidence assessment."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from demand_forecast.application.dto import PointPrediction
from demand_forecast.domain.entities import ForecastPoint


def _clip(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


@dataclass(frozen=True, slots=True)
class CalibratedPrediction:
    point: float
    lower: float
    upper: float


class ConformalCalibrator:
    """Symmetric split-conformal calibration from out-of-fold residuals."""

    def __init__(self, coverage: float = 0.9, *, minimum_samples: int = 3) -> None:
        if not 0.5 < coverage < 1.0:
            raise ValueError("coverage must be between 0.5 and 1")
        if minimum_samples < 1:
            raise ValueError("minimum_samples must be positive")
        self.coverage = coverage
        self.minimum_samples = minimum_samples
        self._scores: tuple[float, ...] = ()
        self._radius: float | None = None

    @property
    def sample_count(self) -> int:
        return len(self._scores)

    @property
    def radius(self) -> float:
        if self._radius is None:
            raise ValueError("calibrator has not been fitted")
        return self._radius

    @property
    def empirical_coverage(self) -> float:
        radius = self.radius
        return sum(score <= radius for score in self._scores) / len(self._scores)

    def fit(self, residuals: Iterable[float]) -> ConformalCalibrator:
        scores = sorted(abs(float(value)) for value in residuals if math.isfinite(float(value)))
        if len(scores) < self.minimum_samples:
            raise ValueError(
                f"at least {self.minimum_samples} finite calibration residuals are required"
            )
        # Finite-sample conformal rank: ceil((n + 1) * (1 - alpha)).
        rank = min(len(scores), math.ceil((len(scores) + 1) * self.coverage))
        self._scores = tuple(scores)
        self._radius = scores[rank - 1]
        return self

    def calibrate(
        self,
        point: float,
        *,
        lower_bound: float = -math.inf,
        upper_bound: float = math.inf,
    ) -> CalibratedPrediction:
        if lower_bound > upper_bound:
            raise ValueError("lower_bound cannot exceed upper_bound")
        bounded_point = _clip(float(point), lower_bound, upper_bound)
        lower = _clip(bounded_point - self.radius, lower_bound, upper_bound)
        upper = _clip(bounded_point + self.radius, lower_bound, upper_bound)
        return CalibratedPrediction(bounded_point, lower, upper)


@dataclass(frozen=True, slots=True)
class ConfidenceAssessment:
    """A documented forecast-quality score, not a probability of correctness."""

    score: float
    level: str
    components: dict[str, float]


def assess_confidence(
    *,
    nominal_coverage: float,
    empirical_coverage: float,
    calibration_samples: int,
    minimum_calibration_samples: int,
    interval_width: float,
    reference_scale: float,
    model_error: float,
    baseline_error: float,
) -> ConfidenceAssessment:
    """Combine calibration, sharpness, sample adequacy, and baseline skill."""

    if minimum_calibration_samples < 1:
        raise ValueError("minimum_calibration_samples must be positive")
    if reference_scale <= 0:
        raise ValueError("reference_scale must be positive")
    coverage_quality = _clip(
        1.0 - abs(empirical_coverage - nominal_coverage) / 0.15,
        0.0,
        1.0,
    )
    sharpness = _clip(1.0 - interval_width / reference_scale, 0.0, 1.0)
    data_sufficiency = _clip(calibration_samples / minimum_calibration_samples, 0.0, 1.0)
    if baseline_error <= 0:
        skill = 1.0 if model_error <= 0 else 0.0
    else:
        skill = _clip(1.0 - model_error / baseline_error, 0.0, 1.0)
    components = {
        "coverage_quality": coverage_quality,
        "sharpness": sharpness,
        "data_sufficiency": data_sufficiency,
        "baseline_skill": skill,
    }
    score = sum(components.values()) / len(components)
    level = "high" if score >= 0.75 else "medium" if score >= 0.5 else "low"
    return ConfidenceAssessment(score=score, level=level, components=components)


def forecast_points_from_calibrator(
    predictions: Sequence[PointPrediction],
    calibrator: ConformalCalibrator,
    assessment: ConfidenceAssessment,
    *,
    lower_bound: float = -math.inf,
    upper_bound: float = math.inf,
) -> tuple[ForecastPoint, ...]:
    """Convert application point predictions to bounded domain forecast points."""

    points: list[ForecastPoint] = []
    for prediction in predictions:
        calibrated = calibrator.calibrate(
            prediction.value,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )
        points.append(
            ForecastPoint(
                date=prediction.date,
                value=calibrated.point,
                lower=calibrated.lower,
                upper=calibrated.upper,
                confidence=assessment.score,
                confidence_components=assessment.components,
            )
        )
    return tuple(points)
