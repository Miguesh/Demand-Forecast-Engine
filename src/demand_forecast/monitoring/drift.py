from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class FeatureDrift:
    feature: str
    reference_mean: float
    current_mean: float
    standardized_mean_shift: float
    reference_missing_rate: float
    current_missing_rate: float
    drifted: bool


class NumericDriftMonitor:
    """Dependency-light hook for scheduled feature drift checks."""

    def __init__(
        self, *, mean_shift_threshold: float = 0.5, missing_rate_delta: float = 0.1
    ) -> None:
        if mean_shift_threshold <= 0 or not 0 <= missing_rate_delta <= 1:
            raise ValueError("invalid drift thresholds")
        self.mean_shift_threshold = mean_shift_threshold
        self.missing_rate_delta = missing_rate_delta

    def compare(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        features: tuple[str, ...],
    ) -> tuple[FeatureDrift, ...]:
        results: list[FeatureDrift] = []
        for feature in features:
            if feature not in reference or feature not in current:
                raise ValueError(f"missing drift feature {feature!r}")
            reference_values = pd.to_numeric(reference[feature], errors="coerce")
            current_values = pd.to_numeric(current[feature], errors="coerce")
            reference_mean = float(reference_values.mean())
            current_mean = float(current_values.mean())
            reference_std = float(reference_values.std(ddof=0))
            if not np.isfinite(reference_std) or reference_std < 1e-12:
                shift = (
                    0.0
                    if np.isclose(reference_mean, current_mean, equal_nan=True)
                    else float("inf")
                )
            else:
                shift = abs(current_mean - reference_mean) / reference_std
            reference_missing = float(reference_values.isna().mean())
            current_missing = float(current_values.isna().mean())
            drifted = (
                shift > self.mean_shift_threshold
                or abs(current_missing - reference_missing) > self.missing_rate_delta
            )
            results.append(
                FeatureDrift(
                    feature=feature,
                    reference_mean=reference_mean,
                    current_mean=current_mean,
                    standardized_mean_shift=shift,
                    reference_missing_rate=reference_missing,
                    current_missing_rate=current_missing,
                    drifted=drifted,
                )
            )
        return tuple(results)
