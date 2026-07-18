from __future__ import annotations

from datetime import date

import pytest

from demand_forecast.application.dto import PointPrediction
from demand_forecast.forecasting.intervals import (
    ConformalCalibrator,
    assess_confidence,
    forecast_points_from_calibrator,
)


def test_finite_sample_conformal_quantile_uses_higher_rank() -> None:
    calibrator = ConformalCalibrator(coverage=0.8).fit(range(1, 10))

    assert calibrator.sample_count == 9
    assert calibrator.radius == 8.0
    assert calibrator.empirical_coverage == pytest.approx(8.0 / 9.0)


def test_conformal_interval_respects_physical_bounds_and_order() -> None:
    calibrator = ConformalCalibrator(coverage=0.75).fit([0.05, 0.1, 0.2])

    prediction = calibrator.calibrate(0.95, lower_bound=0.0, upper_bound=1.0)

    assert prediction.point == 0.95
    assert prediction.lower == pytest.approx(0.75)
    assert prediction.upper == 1.0
    assert prediction.lower <= prediction.point <= prediction.upper


def test_conformal_requires_enough_finite_residuals() -> None:
    with pytest.raises(ValueError, match="finite calibration residuals"):
        ConformalCalibrator(minimum_samples=3).fit([0.1, float("nan")])


def test_confidence_is_transparent_quality_score() -> None:
    assessment = assess_confidence(
        nominal_coverage=0.9,
        empirical_coverage=0.9,
        calibration_samples=100,
        minimum_calibration_samples=50,
        interval_width=0.2,
        reference_scale=1.0,
        model_error=5.0,
        baseline_error=10.0,
    )

    assert assessment.score == pytest.approx(0.825)
    assert assessment.level == "high"
    assert assessment.components == {
        "coverage_quality": 1.0,
        "sharpness": 0.8,
        "data_sufficiency": 1.0,
        "baseline_skill": 0.5,
    }


def test_point_predictions_convert_to_domain_forecast_points() -> None:
    calibrator = ConformalCalibrator(coverage=0.8).fit([0.1, 0.1, 0.2, 0.2])
    assessment = assess_confidence(
        nominal_coverage=0.8,
        empirical_coverage=calibrator.empirical_coverage,
        calibration_samples=calibrator.sample_count,
        minimum_calibration_samples=4,
        interval_width=0.4,
        reference_scale=1.0,
        model_error=1.0,
        baseline_error=2.0,
    )

    points = forecast_points_from_calibrator(
        (PointPrediction(date(2025, 1, 1), 0.9),),
        calibrator,
        assessment,
        lower_bound=0.0,
        upper_bound=1.0,
    )

    assert len(points) == 1
    assert points[0].lower <= points[0].value <= points[0].upper
    assert points[0].upper == 1.0
    assert points[0].confidence == assessment.score
