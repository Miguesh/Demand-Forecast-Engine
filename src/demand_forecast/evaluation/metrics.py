"""Forecast metrics with explicit behavior for zero-volume series."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _pairs(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have equal lengths")
    if not actual:
        raise ValueError("at least one prediction is required")
    pairs = tuple(
        (float(left), float(right)) for left, right in zip(actual, predicted, strict=True)
    )
    if any(not math.isfinite(value) for pair in pairs for value in pair):
        raise ValueError("metrics require finite values")
    return pairs


def mean_absolute_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    pairs = _pairs(actual, predicted)
    return sum(abs(forecast - observed) for observed, forecast in pairs) / len(pairs)


def root_mean_squared_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    pairs = _pairs(actual, predicted)
    return math.sqrt(sum((forecast - observed) ** 2 for observed, forecast in pairs) / len(pairs))


def mean_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Signed bias where positive values indicate over-forecasting."""

    pairs = _pairs(actual, predicted)
    return sum(forecast - observed for observed, forecast in pairs) / len(pairs)


def weighted_absolute_percentage_error(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> float:
    pairs = _pairs(actual, predicted)
    denominator = sum(abs(observed) for observed, _ in pairs)
    if denominator == 0:
        return math.nan
    return sum(abs(forecast - observed) for observed, forecast in pairs) / denominator


def mean_absolute_scaled_error(
    actual: Sequence[float],
    predicted: Sequence[float],
    *,
    season_length: int = 7,
) -> float:
    pairs = _pairs(actual, predicted)
    if season_length < 1:
        raise ValueError("season_length must be positive")
    observed = [pair[0] for pair in pairs]
    if len(observed) <= season_length:
        return math.nan
    scale = sum(
        abs(observed[index] - observed[index - season_length])
        for index in range(season_length, len(observed))
    ) / (len(observed) - season_length)
    if scale == 0:
        return math.nan
    return mean_absolute_error(actual, predicted) / scale


def evaluate_predictions(
    actual: Sequence[float],
    predicted: Sequence[float],
    *,
    season_length: int = 7,
) -> dict[str, float]:
    """Calculate the standard point-forecast metric set."""

    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
        "wape": weighted_absolute_percentage_error(actual, predicted),
        "bias": mean_error(actual, predicted),
        "mase": mean_absolute_scaled_error(
            actual,
            predicted,
            season_length=season_length,
        ),
    }


def empirical_interval_coverage(
    actual: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> float:
    if len(actual) != len(lower) or len(actual) != len(upper):
        raise ValueError("actual, lower, and upper must have equal lengths")
    if not actual:
        raise ValueError("at least one interval is required")
    triples = tuple(zip(actual, lower, upper, strict=True))
    if any(low > high for _, low, high in triples):
        raise ValueError("interval lower bounds cannot exceed upper bounds")
    return sum(low <= value <= high for value, low, high in triples) / len(triples)


def mean_interval_width(lower: Sequence[float], upper: Sequence[float]) -> float:
    if len(lower) != len(upper):
        raise ValueError("lower and upper must have equal lengths")
    if not lower:
        raise ValueError("at least one interval is required")
    pairs = tuple(zip(lower, upper, strict=True))
    if any(low > high for low, high in pairs):
        raise ValueError("interval lower bounds cannot exceed upper bounds")
    return sum(high - low for low, high in pairs) / len(pairs)


def interval_score(
    actual: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    coverage: float,
) -> float:
    """Mean Winkler interval score; lower is better."""

    if not 0 < coverage < 1:
        raise ValueError("coverage must be between zero and one")
    if len(actual) != len(lower) or len(actual) != len(upper) or not actual:
        raise ValueError("actual, lower, and upper must have equal non-zero lengths")
    alpha = 1.0 - coverage
    scores: list[float] = []
    for value, low, high in zip(actual, lower, upper, strict=True):
        if low > high:
            raise ValueError("interval lower bounds cannot exceed upper bounds")
        score = high - low
        if value < low:
            score += 2.0 / alpha * (low - value)
        elif value > high:
            score += 2.0 / alpha * (value - high)
        scores.append(score)
    return sum(scores) / len(scores)
