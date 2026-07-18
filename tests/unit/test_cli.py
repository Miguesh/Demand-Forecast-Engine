from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from demand_forecast import cli


def _canonical_frame(length: int = 35) -> pd.DataFrame:
    start = date(2026, 1, 1)
    return pd.DataFrame(
        [
            {
                "property_id": "property-1",
                "date": start + timedelta(days=index),
                "occupancy": (index % 7 + 1) / 10,
                "demand": float(index % 7 + 1),
                "revenue": float((index % 7 + 1) * 100),
                "capacity_units": 10,
                "sellable_units": 10,
                "occupied_units": index % 7 + 1,
                "demand_is_proxy": True,
                "event_count": index % 2,
            }
            for index in range(length)
        ]
    )


def test_cli_ingest_writes_canonical_data_quality_and_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    properties = tmp_path / "properties.csv"
    reservations = tmp_path / "reservations.csv"
    output = tmp_path / "normalized" / "canonical.csv"
    pd.DataFrame(
        [
            {
                "property_id": "property-1",
                "timezone": "UTC",
                "currency": "USD",
                "capacity_units": 1,
            }
        ]
    ).to_csv(properties, index=False)
    pd.DataFrame(
        [
            {
                "reservation_id": "reservation-1",
                "property_id": "property-1",
                "booked_at": datetime(2025, 12, 1, tzinfo=UTC).isoformat(),
                "check_in": "2026-01-10",
                "check_out": "2026-01-12",
                "status": "confirmed",
                "total_revenue": 200,
                "currency": "USD",
                "units": 1,
            }
        ]
    ).to_csv(reservations, index=False)

    exit_code = cli.main(
        [
            "ingest",
            "--reservations",
            str(reservations),
            "--properties",
            str(properties),
            "--as-of",
            "2026-01-01T00:00:00Z",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert len(pd.read_csv(output)) == 2
    quality = json.loads(output.with_suffix(".quality.json").read_text(encoding="utf-8"))
    assert quality["valid"] is True
    assert len(quality["data_fingerprint"]) == 64
    summary = json.loads(capsys.readouterr().out)
    assert summary == {"rows": 2, "fingerprint": quality["data_fingerprint"]}


def test_cli_trains_then_forecasts_with_promoted_baseline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_path = tmp_path / "canonical.csv"
    artifact_dir = tmp_path / "artifacts"
    forecast_path = tmp_path / "forecast.json"
    future_path = tmp_path / "future.csv"
    _canonical_frame().to_csv(data_path, index=False)
    pd.DataFrame(
        [
            {"date": date(2026, 2, 5) + timedelta(days=index), "event_count": index}
            for index in range(3)
        ]
    ).to_csv(future_path, index=False)

    train_exit = cli.main(
        [
            "train",
            "--data",
            str(data_path),
            "--artifacts",
            str(artifact_dir),
            "--property-id",
            "property-1",
            "--targets",
            "demand",
            "--models",
            "seasonal_naive",
            "--minimum-train-size",
            "28",
            "--validation-horizon",
            "7",
            "--max-folds",
            "1",
        ]
    )

    assert train_exit == 0
    training_output = json.loads(capsys.readouterr().out)
    assert training_output["trained"][0]["champion"] == "seasonal_naive"
    assert training_output["trained"][0]["target"] == "demand"

    forecast_exit = cli.main(
        [
            "forecast",
            "--artifacts",
            str(artifact_dir),
            "--property-id",
            "property-1",
            "--target",
            "demand",
            "--start-date",
            "2026-02-05",
            "--horizon",
            "3",
            "--future-features",
            str(future_path),
            "--output",
            str(forecast_path),
        ]
    )

    assert forecast_exit == 0
    payload = json.loads(forecast_path.read_text(encoding="utf-8"))
    assert payload["property_id"] == "property-1"
    assert payload["target"] == "demand"
    assert payload["model_name"] == "seasonal_naive"
    assert len(payload["points"]) == 3
    assert all(point["lower"] <= point["value"] <= point["upper"] for point in payload["points"])


def test_cli_candidate_policy_and_error_boundary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candidates = cli._candidates(["prophet"])
    assert list(candidates) == ["seasonal_naive", "prophet"]
    with pytest.raises(ValueError, match="unknown model"):
        cli._candidates(["unknown"])

    exit_code = cli.main(
        [
            "forecast",
            "--artifacts",
            str(tmp_path / "missing-artifacts"),
            "--property-id",
            "missing-property",
            "--target",
            "demand",
            "--start-date",
            "2026-01-01",
            "--horizon",
            "1",
        ]
    )

    assert exit_code == 2
    assert "error: No champion model exists" in capsys.readouterr().err


def test_cli_rejects_future_feature_file_without_date(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    future_path = tmp_path / "future.csv"
    pd.DataFrame({"event_count": [1]}).to_csv(future_path, index=False)

    exit_code = cli.main(
        [
            "forecast",
            "--artifacts",
            str(tmp_path / "artifacts"),
            "--property-id",
            "property-1",
            "--target",
            "demand",
            "--start-date",
            "2026-01-01",
            "--future-features",
            str(future_path),
        ]
    )

    assert exit_code == 2
    assert "future feature data must contain a date column" in capsys.readouterr().err


def test_cli_write_frame_supports_parquet_and_rejects_unknown_suffix(tmp_path: Path) -> None:
    frame = pd.DataFrame({"value": [1]})
    parquet_path = tmp_path / "nested" / "output.parquet"

    cli._write_frame(frame, parquet_path)

    pd.testing.assert_frame_equal(pd.read_parquet(parquet_path), frame)
    with pytest.raises(ValueError, match="output must use"):
        cli._write_frame(frame, tmp_path / "output.txt")
