from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from demand_forecast.application.services.forecast import ForecastService
from demand_forecast.application.services.training import TrainingService
from demand_forecast.config import Settings
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import DemandForecastError
from demand_forecast.forecasting import (
    LazyMlflowTracker,
    ProphetForecastModel,
    SeasonalNaiveModel,
    XGBoostForecastModel,
)
from demand_forecast.infrastructure.artifacts import LocalModelArtifactRepository
from demand_forecast.infrastructure.clock import SystemClock
from demand_forecast.ingestion.pipeline import CanonicalDataset, IngestionPipeline
from demand_forecast.ingestion.readers import read_table
from demand_forecast.monitoring.logging import configure_logging
from demand_forecast.monitoring.metrics import PrometheusMetrics


def _date(value: str) -> date:
    return date.fromisoformat(value)


def _datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        frame.to_parquet(path, index=False)
    else:
        raise ValueError("output must use .csv or .parquet")


def _load_canonical(path: Path) -> CanonicalDataset:
    return CanonicalDataset.from_frame(read_table(path))


def _feature_value(value: Any) -> str | int | float | bool | None:
    if value is None or bool(pd.isna(value)):
        return None
    if isinstance(value, (str, bool, int, float)):
        return value
    scalar_converter = getattr(value, "item", None)
    if callable(scalar_converter):
        return _feature_value(scalar_converter())
    raise ValueError(f"unsupported future feature value type: {type(value).__name__}")


def _candidates(names: list[str]) -> dict[str, Any]:
    available: dict[str, Any] = {
        "seasonal_naive": SeasonalNaiveModel,
        "prophet": ProphetForecastModel,
        "xgboost": XGBoostForecastModel,
    }
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise ValueError(f"unknown model(s): {', '.join(unknown)}")
    selected = {name: available[name] for name in names}
    if "seasonal_naive" not in selected:
        selected = {"seasonal_naive": SeasonalNaiveModel, **selected}
    return selected


def _settings(args: argparse.Namespace) -> Settings:
    values: dict[str, Any] = {}
    if getattr(args, "artifacts", None):
        values["artifact_dir"] = args.artifacts
    return Settings(**values)


def ingest_command(args: argparse.Namespace) -> int:
    dataset = IngestionPipeline().from_paths(
        reservations_path=args.reservations,
        properties_path=args.properties,
        inventory_path=args.inventory,
        weather_path=args.weather,
        events_path=args.events,
        demand_signals_path=args.demand_signals,
        start_date=args.start_date,
        end_date=args.end_date,
        as_of=args.as_of,
    )
    _write_frame(dataset.to_frame(), args.output)
    report_path = args.quality_report or args.output.with_suffix(".quality.json")
    report_path.write_text(
        json.dumps(
            {**dataset.quality.as_dict(), "data_fingerprint": dataset.fingerprint},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(dataset.observations), "fingerprint": dataset.fingerprint}))
    return 0


def train_command(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_runtime_directories()
    dataset = _load_canonical(args.data)
    tracker = LazyMlflowTracker(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment,
        enabled=args.mlflow or settings.mlflow_enabled,
    )
    service = TrainingService(
        LocalModelArtifactRepository(settings.artifact_dir),
        tracker,
        SystemClock(),
        PrometheusMetrics(),
    )
    property_ids = args.property_id or sorted({item.property_id for item in dataset.observations})
    targets = [ForecastTarget(value) for value in args.targets]
    outcomes: list[dict[str, object]] = []
    for property_id in property_ids:
        for target in targets:
            outcome = service.train_and_promote(
                observations=dataset.observations,
                property_id=property_id,
                target=target,
                candidates=_candidates(args.models),
                minimum_train_size=args.minimum_train_size,
                validation_horizon=args.validation_horizon,
                fold_step=args.fold_step,
                max_folds=args.max_folds,
                interval_coverage=args.interval_coverage,
            )
            outcomes.append(
                {
                    "property_id": property_id,
                    "target": target.value,
                    "champion": outcome.champion.model_name,
                    "model_version": outcome.champion.model_version,
                    "metrics": dict(outcome.champion.metrics),
                    "candidate_metrics": {
                        key: dict(value) for key, value in outcome.candidate_metrics.items()
                    },
                    "failed_candidates": dict(outcome.failed_candidates),
                }
            )
    print(json.dumps({"trained": outcomes}, indent=2, default=str))
    return 0


def forecast_command(args: argparse.Namespace) -> int:
    settings = _settings(args)
    future_features: dict[date, dict[str, str | int | float | bool | None]] = {}
    if args.future_features:
        frame = read_table(args.future_features)
        if "date" not in frame:
            raise ValueError("future feature data must contain a date column")
        for raw_row in frame.astype(object).to_dict(orient="records"):
            date_value = cast(Any, raw_row.pop("date"))
            row_date = pd.Timestamp(date_value).date()
            row = {str(key): _feature_value(value) for key, value in raw_row.items()}
            future_features[row_date] = row
    service = ForecastService(
        LocalModelArtifactRepository(settings.artifact_dir),
        SystemClock(),
        PrometheusMetrics(),
        default_interval_coverage=settings.default_interval_coverage,
        max_horizon_days=settings.max_forecast_horizon_days,
    )
    result = service.forecast(
        property_id=args.property_id,
        target=ForecastTarget(args.target),
        start_date=args.start_date,
        horizon_days=args.horizon,
        future_features=future_features,
        interval_coverage=args.interval_coverage,
        model_version=args.model_version,
    )
    payload = {
        "property_id": result.property_id,
        "target": result.target.value,
        "model_name": result.model_name,
        "model_version": result.model_version,
        "generated_at": result.generated_at.isoformat(),
        "interval_coverage": result.interval_coverage,
        "points": [
            {
                "date": item.date.isoformat(),
                "value": item.value,
                "lower": item.lower,
                "upper": item.upper,
                "confidence": item.confidence,
                "confidence_components": dict(item.confidence_components),
            }
            for item in result.points
        ],
        "metadata": dict(result.metadata),
    }
    output = json.dumps(payload, indent=2, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="demand-forecast")
    parser.add_argument("--log-level", default="WARNING")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Validate and normalize source data")
    ingest.add_argument("--reservations", type=Path, required=True)
    ingest.add_argument("--properties", type=Path, required=True)
    ingest.add_argument("--inventory", type=Path)
    ingest.add_argument("--weather", type=Path)
    ingest.add_argument("--events", type=Path)
    ingest.add_argument("--demand-signals", type=Path)
    ingest.add_argument("--start-date", type=_date)
    ingest.add_argument("--end-date", type=_date)
    ingest.add_argument("--as-of", type=_datetime)
    ingest.add_argument("--output", type=Path, required=True)
    ingest.add_argument("--quality-report", type=Path)
    ingest.set_defaults(handler=ingest_command)

    train = subparsers.add_parser("train", help="Backtest, compare, train, and promote models")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    train.add_argument("--property-id", action="append")
    train.add_argument(
        "--targets",
        nargs="+",
        choices=[item.value for item in ForecastTarget],
        default=[item.value for item in ForecastTarget],
    )
    train.add_argument(
        "--models",
        nargs="+",
        choices=["seasonal_naive", "prophet", "xgboost"],
        default=["seasonal_naive", "prophet", "xgboost"],
    )
    train.add_argument("--minimum-train-size", type=int, default=28)
    train.add_argument("--validation-horizon", type=int, default=7)
    train.add_argument("--fold-step", type=int, default=7)
    train.add_argument("--max-folds", type=int, default=8)
    train.add_argument("--interval-coverage", type=float, default=0.9)
    train.add_argument("--mlflow", action="store_true")
    train.set_defaults(handler=train_command)

    forecast = subparsers.add_parser("forecast", help="Forecast with a promoted model")
    forecast.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    forecast.add_argument("--property-id", required=True)
    forecast.add_argument(
        "--target", choices=[item.value for item in ForecastTarget], required=True
    )
    forecast.add_argument("--start-date", type=_date, required=True)
    forecast.add_argument("--horizon", type=int, default=30)
    forecast.add_argument("--future-features", type=Path)
    forecast.add_argument("--interval-coverage", type=float)
    forecast.add_argument("--model-version")
    forecast.add_argument("--output", type=Path)
    forecast.set_defaults(handler=forecast_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(level=args.log_level, json_logs=False)
    try:
        return int(args.handler(args))
    except (DemandForecastError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
