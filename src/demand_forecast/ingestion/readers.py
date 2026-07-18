from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ValidationError

from demand_forecast.domain.errors import DataValidationError


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists() or not path.is_file():
        raise DataValidationError(f"Input file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise DataValidationError(f"Unsupported input format {suffix!r}; use CSV or Parquet")


def parse_records[RecordT: BaseModel](
    frame: pd.DataFrame, record_type: type[RecordT], *, source: str
) -> tuple[RecordT, ...]:
    records: list[RecordT] = []
    errors: list[dict[str, object]] = []
    raw_rows = frame.astype(object).to_dict(orient="records")
    for row_number, raw_row in enumerate(raw_rows, start=2):
        row = {
            key: None if value is None or bool(pd.isna(value)) else value
            for key, value in raw_row.items()
        }
        try:
            records.append(record_type.model_validate(row))
        except ValidationError as exc:
            for error in exc.errors(include_url=False):
                errors.append(
                    {
                        "source": source,
                        "row": row_number,
                        "field": ".".join(str(part) for part in error["loc"]),
                        "message": error["msg"],
                        "type": error["type"],
                    }
                )
    if errors:
        raise DataValidationError(
            f"{source} failed schema validation with {len(errors)} error(s)",
            errors=errors,
        )
    return tuple(records)
