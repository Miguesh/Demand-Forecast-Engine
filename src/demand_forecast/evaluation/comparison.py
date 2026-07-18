"""Baseline-gated candidate comparison."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from demand_forecast.application.ports import ModelFactory
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ModelTrainingError
from demand_forecast.evaluation.backtesting import (
    BacktestResult,
    RollingOriginSplitter,
    run_backtest,
)


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    champion_name: str
    target: ForecastTarget
    candidates: Mapping[str, BacktestResult]
    failed_candidates: Mapping[str, str]
    primary_metric: str
    baseline_improvement: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", MappingProxyType(dict(self.candidates)))
        object.__setattr__(
            self,
            "failed_candidates",
            MappingProxyType(dict(self.failed_candidates)),
        )


def _metric(result: BacktestResult, name: str) -> float:
    value = float(result.metrics[name])
    if math.isfinite(value):
        return value
    return float(result.metrics["mae"])


def _relative_improvement(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return 0.0 if candidate == 0 else -math.inf
    return (baseline - candidate) / baseline


def compare_candidates(
    candidates: Mapping[str, ModelFactory],
    observations: Sequence[DailyObservation],
    target: ForecastTarget,
    splitter: RollingOriginSplitter,
    *,
    baseline_name: str = "seasonal_naive",
    minimum_relative_improvement: float = 0.02,
    maximum_rmse_regression: float = 0.01,
) -> ComparisonResult:
    """Select a candidate only when it materially and safely beats the baseline."""

    if baseline_name not in candidates:
        raise ValueError(f"baseline candidate {baseline_name!r} is required")
    results: dict[str, BacktestResult] = {}
    failures: dict[str, str] = {}
    for name, factory in candidates.items():
        try:
            results[name] = run_backtest(factory, observations, target, splitter)
        except Exception as exc:  # candidate isolation is intentional
            failures[name] = f"{type(exc).__name__}: {exc}"
    if baseline_name not in results:
        detail = failures.get(baseline_name, "unknown baseline failure")
        raise ModelTrainingError(f"baseline backtest failed: {detail}")

    primary_metric = "mae" if target is ForecastTarget.OCCUPANCY else "wape"
    baseline = results[baseline_name]
    baseline_primary = _metric(baseline, primary_metric)
    baseline_rmse = _metric(baseline, "rmse")
    champion_name = baseline_name
    champion_improvement = 0.0
    eligible: list[tuple[float, int, str, float]] = []
    for order, (name, result) in enumerate(results.items()):
        if name == baseline_name:
            continue
        candidate_primary = _metric(result, primary_metric)
        improvement = _relative_improvement(baseline_primary, candidate_primary)
        candidate_rmse = _metric(result, "rmse")
        rmse_ok = (
            candidate_rmse <= baseline_rmse * (1.0 + maximum_rmse_regression)
            if baseline_rmse > 0
            else candidate_rmse == 0
        )
        if improvement >= minimum_relative_improvement and rmse_ok:
            eligible.append((candidate_primary, order, name, improvement))
    if eligible:
        _, _, champion_name, champion_improvement = min(eligible)
    return ComparisonResult(
        champion_name=champion_name,
        target=target,
        candidates=results,
        failed_candidates=failures,
        primary_metric=primary_metric,
        baseline_improvement=champion_improvement,
    )
