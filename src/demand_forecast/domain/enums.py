from enum import StrEnum


class ReservationStatus(StrEnum):
    CONFIRMED = "confirmed"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    NO_SHOW = "no_show"


class ForecastTarget(StrEnum):
    OCCUPANCY = "occupancy"
    DEMAND = "demand"
    REVENUE = "revenue"


class ModelKind(StrEnum):
    SEASONAL_NAIVE = "seasonal_naive"
    PROPHET = "prophet"
    XGBOOST = "xgboost"
