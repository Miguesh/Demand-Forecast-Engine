from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class PrometheusMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.http_requests = Counter(
            "dfe_http_requests_total",
            "HTTP requests",
            ("method", "route", "status_class"),
            registry=self.registry,
        )
        self.http_duration = Histogram(
            "dfe_http_request_duration_seconds",
            "HTTP request latency",
            ("method", "route"),
            registry=self.registry,
        )
        self.http_in_progress = Gauge(
            "dfe_http_requests_in_progress",
            "HTTP requests currently being handled",
            registry=self.registry,
        )
        self.forecast_requests = Counter(
            "dfe_forecast_requests_total",
            "Forecast requests by model and target",
            ("model_name", "target"),
            registry=self.registry,
        )
        self.forecast_duration = Histogram(
            "dfe_model_inference_duration_seconds",
            "Forecast inference latency",
            ("model_name", "target", "horizon_bucket"),
            registry=self.registry,
        )
        self.training_runs = Counter(
            "dfe_model_training_runs_total",
            "Model training runs",
            ("model_name", "target", "status"),
            registry=self.registry,
        )
        self.training_duration = Histogram(
            "dfe_model_training_duration_seconds",
            "Model training latency",
            ("model_name", "target"),
            registry=self.registry,
        )
        self.data_quality_failures = Counter(
            "dfe_data_quality_failures_total",
            "Data quality failures",
            ("check",),
            registry=self.registry,
        )

    @staticmethod
    def horizon_bucket(horizon: int) -> str:
        if horizon <= 7:
            return "01_07"
        if horizon <= 30:
            return "08_30"
        if horizon <= 90:
            return "31_90"
        return "91_plus"

    def record_forecast(
        self,
        model_name: str,
        target: str,
        horizon: int,
        duration_seconds: float,
    ) -> None:
        self.forecast_requests.labels(model_name=model_name, target=target).inc()
        self.forecast_duration.labels(
            model_name=model_name,
            target=target,
            horizon_bucket=self.horizon_bucket(horizon),
        ).observe(duration_seconds)

    def record_training(
        self,
        model_name: str,
        target: str,
        status: str,
        duration_seconds: float,
    ) -> None:
        self.training_runs.labels(model_name=model_name, target=target, status=status).inc()
        self.training_duration.labels(model_name=model_name, target=target).observe(
            duration_seconds
        )

    def record_data_quality(self, check: str, failures: int) -> None:
        self.data_quality_failures.labels(check=check).inc(failures)

    def render(self) -> bytes:
        return generate_latest(self.registry)
