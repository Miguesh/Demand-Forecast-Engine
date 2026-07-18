from __future__ import annotations

import math

import pandas as pd
import pytest

from demand_forecast.monitoring.drift import NumericDriftMonitor
from demand_forecast.monitoring.metrics import PrometheusMetrics


def test_numeric_drift_hook_detects_distribution_and_missingness_changes() -> None:
    reference = pd.DataFrame(
        {
            "stable": [1.0, 2.0, 3.0, 4.0],
            "shifted": [1.0, 2.0, 3.0, 4.0],
            "missing": [1.0, 2.0, 3.0, 4.0],
        }
    )
    current = pd.DataFrame(
        {
            "stable": [1.0, 2.0, 3.0, 4.0],
            "shifted": [10.0, 11.0, 12.0, 13.0],
            "missing": [1.0, None, None, None],
        }
    )

    results = NumericDriftMonitor(
        mean_shift_threshold=1.0,
        missing_rate_delta=0.25,
    ).compare(reference, current, ("stable", "shifted", "missing"))
    by_feature = {item.feature: item for item in results}

    assert by_feature["stable"].drifted is False
    assert by_feature["shifted"].drifted is True
    assert by_feature["shifted"].standardized_mean_shift > 1
    assert by_feature["missing"].drifted is True
    assert by_feature["missing"].current_missing_rate == 0.75


def test_numeric_drift_handles_constant_reference_and_missing_feature() -> None:
    monitor = NumericDriftMonitor()
    result = monitor.compare(
        pd.DataFrame({"value": [1, 1, 1]}),
        pd.DataFrame({"value": [2, 2, 2]}),
        ("value",),
    )[0]

    assert math.isinf(result.standardized_mean_shift)
    assert result.drifted is True
    with pytest.raises(ValueError, match="missing drift feature"):
        monitor.compare(pd.DataFrame({"value": [1]}), pd.DataFrame(), ("value",))


def test_prometheus_metrics_hooks_emit_bounded_labels_and_counts() -> None:
    metrics = PrometheusMetrics()
    for horizon in (7, 8, 31, 91):
        metrics.record_forecast("seasonal_naive", "demand", horizon, 0.01)
    metrics.record_training("seasonal_naive", "demand", "success", 1.25)
    metrics.record_data_quality("schema", 3)

    rendered = metrics.render().decode("utf-8")

    assert (
        'dfe_forecast_requests_total{model_name="seasonal_naive",target="demand"} 4.0' in rendered
    )
    assert 'horizon_bucket="01_07"' in rendered
    assert 'horizon_bucket="08_30"' in rendered
    assert 'horizon_bucket="31_90"' in rendered
    assert 'horizon_bucket="91_plus"' in rendered
    assert (
        'dfe_model_training_runs_total{model_name="seasonal_naive",status="success",'
        'target="demand"} 1.0'
    ) in rendered
    assert 'dfe_data_quality_failures_total{check="schema"} 3.0' in rendered
