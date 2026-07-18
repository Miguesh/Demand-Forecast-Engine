from __future__ import annotations

import math

import pytest

from demand_forecast.evaluation.metrics import (
    empirical_interval_coverage,
    evaluate_predictions,
    interval_score,
    mean_interval_width,
    weighted_absolute_percentage_error,
)


def test_point_metrics_match_hand_calculation() -> None:
    metrics = evaluate_predictions([1.0, 2.0, 3.0], [2.0, 2.0, 1.0], season_length=1)

    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt(5.0 / 3.0))
    assert metrics["wape"] == pytest.approx(0.5)
    assert metrics["bias"] == pytest.approx(-1.0 / 3.0)
    assert metrics["mase"] == pytest.approx(1.0)


def test_wape_zero_denominator_is_nan_not_infinite() -> None:
    result = weighted_absolute_percentage_error([0.0, 0.0], [0.0, 1.0])

    assert math.isnan(result)


def test_metrics_reject_non_finite_or_misaligned_values() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_predictions([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        evaluate_predictions([1.0], [math.inf])


def test_interval_metrics_measure_coverage_width_and_penalty() -> None:
    actual = [1.0, 5.0]
    lower = [0.0, 2.0]
    upper = [2.0, 4.0]

    assert empirical_interval_coverage(actual, lower, upper) == 0.5
    assert mean_interval_width(lower, upper) == 2.0
    assert interval_score(actual, lower, upper, coverage=0.8) == pytest.approx(7.0)
