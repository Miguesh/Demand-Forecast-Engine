from __future__ import annotations

import hashlib
import json
import statistics
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC

from demand_forecast.application.dto import ModelMetadata, TrainingOutcome
from demand_forecast.application.ports import (
    Clock,
    ExperimentTracker,
    MetricsSink,
    ModelArtifactRepository,
    ModelFactory,
)
from demand_forecast.domain.entities import DailyObservation
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ModelTrainingError
from demand_forecast.evaluation.backtesting import RollingOriginSplitter
from demand_forecast.evaluation.comparison import compare_candidates
from demand_forecast.forecasting.intervals import ConformalCalibrator


def fingerprint_observations(observations: Sequence[DailyObservation]) -> str:
    payload = [
        {
            "property_id": item.property_id,
            "date": item.date.isoformat(),
            "occupancy": item.occupancy,
            "demand": item.demand,
            "revenue": item.revenue,
            "capacity_units": item.capacity_units,
            "sellable_units": item.sellable_units,
            "features": dict(sorted(item.features.items())),
        }
        for item in sorted(observations, key=lambda value: (value.property_id, value.date))
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


class TrainingService:
    def __init__(
        self,
        repository: ModelArtifactRepository,
        tracker: ExperimentTracker,
        clock: Clock,
        metrics: MetricsSink,
    ) -> None:
        self.repository = repository
        self.tracker = tracker
        self.clock = clock
        self.metrics = metrics

    def train_and_promote(
        self,
        *,
        observations: Sequence[DailyObservation],
        property_id: str,
        target: ForecastTarget,
        candidates: Mapping[str, ModelFactory],
        minimum_train_size: int = 28,
        validation_horizon: int = 7,
        fold_step: int = 7,
        max_folds: int = 8,
        interval_coverage: float = 0.9,
    ) -> TrainingOutcome:
        series = tuple(
            sorted(
                (item for item in observations if item.property_id == property_id),
                key=lambda item: item.date,
            )
        )
        if len(series) < minimum_train_size + validation_horizon:
            raise ModelTrainingError(
                f"property {property_id!r} has {len(series)} rows; at least "
                f"{minimum_train_size + validation_horizon} are required"
            )
        if not candidates:
            raise ModelTrainingError("at least one candidate model is required")
        splitter = RollingOriginSplitter(
            minimum_train_size=minimum_train_size,
            horizon=validation_horizon,
            step=fold_step,
            max_folds=max_folds,
        )
        started = time.perf_counter()
        with self.tracker.run(
            f"train-{property_id}-{target.value}",
            tags={"property_id_hash": hashlib.sha256(property_id.encode()).hexdigest()[:12]},
        ) as run:
            run.log_params(
                {
                    "target": target.value,
                    "training_rows": len(series),
                    "minimum_train_size": minimum_train_size,
                    "validation_horizon": validation_horizon,
                    "fold_step": fold_step,
                    "max_folds": max_folds,
                    "interval_coverage": interval_coverage,
                }
            )
            comparison = compare_candidates(candidates, series, target, splitter)
            champion_backtest = comparison.candidates[comparison.champion_name]
            champion = candidates[comparison.champion_name]()
            try:
                champion.fit(series, target)
            except Exception as exc:
                self.metrics.record_training(
                    comparison.champion_name,
                    target.value,
                    "failed",
                    time.perf_counter() - started,
                )
                raise ModelTrainingError(
                    f"champion {comparison.champion_name!r} failed final training: {exc}"
                ) from exc

            residuals = champion_backtest.residuals
            calibrator = ConformalCalibrator(
                interval_coverage,
                minimum_samples=min(3, len(residuals)),
            ).fit(residuals)
            data_fingerprint = fingerprint_observations(series)
            trained_at = self.clock.now().astimezone(UTC)
            model_version = (
                f"{trained_at.strftime('%Y%m%dT%H%M%SZ')}-"
                f"{data_fingerprint[:8]}-{uuid.uuid4().hex[:8]}"
            )
            actual_values = [point.actual for point in champion_backtest.points]
            metrics = dict(champion_backtest.metrics)
            metrics.update(
                {
                    "actual_mean": statistics.fmean(actual_values) if actual_values else 0.0,
                    "interval_coverage": calibrator.empirical_coverage,
                    "interval_radius": calibrator.radius,
                    "baseline_improvement": comparison.baseline_improvement,
                }
            )
            metadata = ModelMetadata(
                property_id=property_id,
                target=target,
                model_name=champion.name,
                model_version=model_version,
                trained_at=trained_at,
                training_rows=len(series),
                training_start=series[0].date,
                training_end=series[-1].date,
                interval_coverage=interval_coverage,
                metrics=metrics,
                feature_names=champion.feature_names,
                data_fingerprint=data_fingerprint,
                demand_is_proxy=any(item.demand_is_proxy for item in series),
                currency=(
                    str(series[0].features["currency"])
                    if series[0].features.get("currency") is not None
                    else None
                ),
            )
            self.repository.save(
                champion,
                metadata,
                tuple(abs(value) for value in residuals),
                promote=True,
            )
            run.log_metrics(metrics)
            run.set_tags(
                {
                    "champion": champion.name,
                    "model_version": model_version,
                    "data_fingerprint": data_fingerprint,
                }
            )
        self.metrics.record_training(
            champion.name,
            target.value,
            "success",
            time.perf_counter() - started,
        )
        return TrainingOutcome(
            champion=metadata,
            candidate_metrics={
                name: dict(result.metrics) for name, result in comparison.candidates.items()
            },
            failed_candidates=comparison.failed_candidates,
        )
