from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib

from demand_forecast.application.dto import ModelMetadata, ModelSummary
from demand_forecast.application.ports import ForecastModel
from demand_forecast.domain.enums import ForecastTarget
from demand_forecast.domain.errors import ModelNotFoundError

SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_component(value: str) -> str:
    cleaned = SAFE_COMPONENT.sub("-", value).strip(".-")[:80] or "entity"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned}-{digest}"


def _metadata_to_dict(metadata: ModelMetadata) -> dict[str, object]:
    return {
        "property_id": metadata.property_id,
        "target": metadata.target.value,
        "model_name": metadata.model_name,
        "model_version": metadata.model_version,
        "trained_at": metadata.trained_at.isoformat(),
        "training_rows": metadata.training_rows,
        "training_start": metadata.training_start.isoformat(),
        "training_end": metadata.training_end.isoformat(),
        "interval_coverage": metadata.interval_coverage,
        "metrics": dict(metadata.metrics),
        "feature_names": list(metadata.feature_names),
        "data_fingerprint": metadata.data_fingerprint,
        "demand_is_proxy": metadata.demand_is_proxy,
        "currency": metadata.currency,
    }


def _metadata_from_dict(payload: dict[str, Any]) -> ModelMetadata:
    return ModelMetadata(
        property_id=str(payload["property_id"]),
        target=ForecastTarget(str(payload["target"])),
        model_name=str(payload["model_name"]),
        model_version=str(payload["model_version"]),
        trained_at=datetime.fromisoformat(str(payload["trained_at"])),
        training_rows=int(payload["training_rows"]),
        training_start=date.fromisoformat(str(payload["training_start"])),
        training_end=date.fromisoformat(str(payload["training_end"])),
        interval_coverage=float(payload["interval_coverage"]),
        metrics={str(key): float(value) for key, value in dict(payload["metrics"]).items()},
        feature_names=tuple(str(item) for item in payload.get("feature_names", [])),
        data_fingerprint=str(payload.get("data_fingerprint", "")),
        demand_is_proxy=bool(payload.get("demand_is_proxy", True)),
        currency=str(payload["currency"]) if payload.get("currency") is not None else None,
    )


class LocalModelArtifactRepository:
    """Versioned local artifact store.

    Artifacts are trusted application outputs. ``joblib`` files must never be loaded
    from an untrusted or user-controlled directory.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _model_root(self, property_id: str, target: ForecastTarget) -> Path:
        path = self.root / _safe_component(property_id) / target.value
        resolved = path.resolve()
        if self.root not in resolved.parents:
            raise ValueError("artifact path escaped configured root")
        return resolved

    def save(
        self,
        model: ForecastModel,
        metadata: ModelMetadata,
        calibration_residuals: Sequence[float],
        *,
        promote: bool,
    ) -> None:
        if metadata.property_id == "" or metadata.model_version == "":
            raise ValueError("artifact metadata identifiers cannot be blank")
        model_root = self._model_root(metadata.property_id, metadata.target)
        model_root.mkdir(parents=True, exist_ok=True)
        version_dir = model_root / _safe_component(metadata.model_version)
        if version_dir.exists():
            raise FileExistsError(f"model version already exists: {metadata.model_version}")

        temp_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=model_root))
        try:
            joblib.dump(model, temp_dir / "model.joblib", compress=3)
            (temp_dir / "metadata.json").write_text(
                json.dumps(_metadata_to_dict(metadata), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            (temp_dir / "calibration.json").write_text(
                json.dumps({"absolute_residuals": list(calibration_residuals)}, indent=2),
                encoding="utf-8",
            )
            temp_dir.replace(version_dir)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

        if promote:
            pointer = model_root / "champion.json"
            staged_pointer = model_root / ".champion.json.tmp"
            staged_pointer.write_text(
                json.dumps({"version": metadata.model_version}, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(staged_pointer, pointer)

    def load(
        self,
        property_id: str,
        target: ForecastTarget,
        version: str | None = None,
    ) -> tuple[ForecastModel, ModelMetadata, tuple[float, ...]]:
        model_root = self._model_root(property_id, target)
        if version is None:
            pointer = model_root / "champion.json"
            if not pointer.exists():
                raise ModelNotFoundError(
                    f"No champion model exists for property {property_id!r} "
                    f"and target {target.value!r}"
                )
            version = str(json.loads(pointer.read_text(encoding="utf-8"))["version"])
        version_dir = model_root / _safe_component(version)
        if not version_dir.exists():
            raise ModelNotFoundError(
                f"Model version {version!r} does not exist for property {property_id!r}"
            )
        metadata = _metadata_from_dict(
            json.loads((version_dir / "metadata.json").read_text(encoding="utf-8"))
        )
        if metadata.property_id != property_id or metadata.target is not target:
            raise ModelNotFoundError("Artifact metadata does not match the requested model")
        calibration_payload = json.loads(
            (version_dir / "calibration.json").read_text(encoding="utf-8")
        )
        residuals = tuple(float(value) for value in calibration_payload["absolute_residuals"])
        model = joblib.load(version_dir / "model.joblib")
        return model, metadata, residuals

    def list_models(self) -> tuple[ModelSummary, ...]:
        summaries: list[ModelSummary] = []
        for metadata_path in self.root.glob("*/*/*/metadata.json"):
            metadata = _metadata_from_dict(json.loads(metadata_path.read_text(encoding="utf-8")))
            pointer = metadata_path.parent.parent / "champion.json"
            champion_version = None
            if pointer.exists():
                champion_version = json.loads(pointer.read_text(encoding="utf-8")).get("version")
            summaries.append(
                ModelSummary(
                    property_id=metadata.property_id,
                    target=metadata.target,
                    model_name=metadata.model_name,
                    model_version=metadata.model_version,
                    trained_at=metadata.trained_at,
                    is_champion=champion_version == metadata.model_version,
                    metrics=metadata.metrics,
                )
            )
        return tuple(sorted(summaries, key=lambda value: value.trained_at, reverse=True))

    def readiness(self) -> tuple[bool, str]:
        if not self.root.exists():
            return False, "artifact_store_unavailable"
        if not any(self.root.glob("*/*/champion.json")):
            return False, "no_champion_models"
        return True, "ready"
