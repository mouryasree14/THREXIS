"""Feature-schema loading and strict input validation (ML_INFERENCE_CONTRACT.md section 2)."""
from __future__ import annotations
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

METADATA_COLUMNS = ("ID", "filename", "RG", "family")  # present in the research CSV; never model inputs


class SchemaError(ValueError):
    """Raised on any input that does not satisfy the frozen schema. `code` is machine-readable."""
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details or {}

    def to_dict(self):
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class FeatureSchema:
    version: str
    feature_names: tuple[str, ...]
    groups: dict[str, list[str]] | None
    raw: dict

    @classmethod
    def load(cls, path: str | Path) -> "FeatureSchema":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        names = tuple(d["feature_names"])
        if len(names) != d["n_features"] or len(set(names)) != len(names):
            raise SchemaError("SCHEMA_CORRUPT", "feature_schema.json is internally inconsistent")
        return cls(d["schema_version"], names, d.get("feature_groups"), d)


def _header_problems(header: list[str]) -> list[str]:
    seen, dup = set(), []
    for h in header:
        if h in seen and h not in dup:
            dup.append(h)
        seen.add(h)
    return dup


def read_feature_csv(data: bytes | str | Path, schema: FeatureSchema, max_rows: int = 1000,
                     max_bytes: int = 50 * 1024 * 1024) -> pd.DataFrame:
    """Parse a feature CSV into a DataFrame (no validation of values yet). Detects duplicate headers
    (pandas would silently rename them)."""
    if isinstance(data, (str, Path)):
        data = Path(data).read_bytes()
    if len(data) > max_bytes:
        raise SchemaError("FILE_TOO_LARGE", f"CSV exceeds {max_bytes} bytes")
    if b"\x00" in data[:4096]:
        raise SchemaError("NOT_TEXT", "File does not look like a text CSV")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise SchemaError("NOT_TEXT", "CSV is not valid UTF-8") from e
    header = next(csv.reader(io.StringIO(text)), None)
    if not header:
        raise SchemaError("EMPTY_INPUT", "CSV has no header row")
    dup = _header_problems(header)
    if dup:
        raise SchemaError("DUPLICATE_COLUMNS", "CSV header contains duplicate column names", {"columns": dup[:20]})
    try:
        df = pd.read_csv(io.StringIO(text), nrows=max_rows + 1)
    except Exception as e:  # malformed CSV
        raise SchemaError("MALFORMED_CSV", f"Could not parse CSV: {type(e).__name__}") from e
    if len(df) > max_rows:
        raise SchemaError("TOO_MANY_ROWS", f"CSV has more than {max_rows} rows")
    return df


def validate_features(df: pd.DataFrame, schema: FeatureSchema, allow_metadata: bool = True,
                      max_rows: int = 1000) -> tuple[pd.DataFrame, dict]:
    """Return (X, report). X has exactly the schema's columns, in schema order, float64, all finite.
    Raises SchemaError otherwise. Columns are matched by NAME, so reordered input is safe and reported."""
    if not isinstance(df, pd.DataFrame):
        raise SchemaError("BAD_TYPE", "Input must be a DataFrame")
    if len(df) == 0:
        raise SchemaError("EMPTY_INPUT", "Input has zero rows")
    if len(df) > max_rows:
        raise SchemaError("TOO_MANY_ROWS", f"Input has {len(df)} rows; limit is {max_rows}")
    cols = list(df.columns)
    dup = _header_problems([str(c) for c in cols])
    if dup:
        raise SchemaError("DUPLICATE_COLUMNS", "Duplicate column names", {"columns": dup[:20]})
    expected = list(schema.feature_names)
    exp_set, got_set = set(expected), set(cols)
    missing = [c for c in expected if c not in got_set]
    if missing:
        raise SchemaError("MISSING_COLUMNS", f"{len(missing)} required feature column(s) missing",
                          {"count": len(missing), "examples": missing[:10]})
    allowed_meta = set(METADATA_COLUMNS) if allow_metadata else set()
    extra = [c for c in cols if c not in exp_set and c not in allowed_meta]
    if extra:
        raise SchemaError("EXTRA_COLUMNS", f"{len(extra)} unexpected column(s)",
                          {"count": len(extra), "examples": [str(c) for c in extra[:10]]})
    dropped_meta = [c for c in cols if c in allowed_meta and c not in exp_set]
    sub = df[expected]
    nonnum = []
    for c in expected:
        if not pd.api.types.is_numeric_dtype(sub[c]) or pd.api.types.is_bool_dtype(sub[c]):
            nonnum.append(c)
    if nonnum:
        raise SchemaError("NON_NUMERIC", f"{len(nonnum)} feature column(s) are not numeric",
                          {"count": len(nonnum), "examples": nonnum[:10]})
    X = sub.to_numpy(dtype=np.float64)
    bad = ~np.isfinite(X)
    if bad.any():
        r, c = np.argwhere(bad)[0]
        raise SchemaError("NON_FINITE", "Input contains NaN or infinite values (no silent imputation is performed)",
                          {"count": int(bad.sum()), "first_row": int(r), "first_column": expected[c]})
    report = {"schema_version": schema.version, "n_rows": int(len(df)), "n_features": len(expected),
              "reordered": cols[:len(expected)] != expected if not dropped_meta else
              [c for c in cols if c in exp_set] != expected,
              "dropped_metadata_columns": dropped_meta}
    return pd.DataFrame(X, columns=expected, index=df.index), report
