from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class IssueSeverity(StrEnum):
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class DataQualityIssue:
    code: str
    message: str
    severity: IssueSeverity
    source: str
    row: int | None = None
    property_id: str | None = None
    date: str | None = None


@dataclass(frozen=True, slots=True)
class DataQualityReport:
    issues: tuple[DataQualityIssue, ...] = ()

    @property
    def errors(self) -> tuple[DataQualityIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity is IssueSeverity.ERROR)

    @property
    def warnings(self) -> tuple[DataQualityIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity is IssueSeverity.WARNING)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, object]:
        return {
            "valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [
                {
                    "code": item.code,
                    "message": item.message,
                    "severity": item.severity.value,
                    "source": item.source,
                    "row": item.row,
                    "property_id": item.property_id,
                    "date": item.date,
                }
                for item in self.issues
            ],
        }
