"""Canonical shot schema and validation helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

CANONICAL_SHOT_COLUMNS = [
    "shot_id",
    "match_id",
    "source",
    "competition",
    "season",
    "team",
    "player",
    "minute",
    "x",
    "y",
    "goal",
    "technique",
    "situation",
    "body_part",
    "under_pressure",
    "first_time",
    "last_action",
    "understat_xg",
    "freeze_frame",
    "gk_dist_to_goal_line",
    "gk_lateral_offset",
    "n_defenders_in_cone",
    "dist_to_nearest_defender",
    "n_teammates_in_cone",
]

SHOT_SCHEMA: dict[str, str] = {
    "shot_id": "string",
    "match_id": "string",
    "source": "string",
    "competition": "string",
    "season": "string",
    "team": "string",
    "player": "string",
    "minute": "Int64",
    "x": "float64",
    "y": "float64",
    "goal": "Int64",
    "technique": "string",
    "situation": "string",
    "body_part": "string",
    "under_pressure": "boolean",
    "first_time": "boolean",
    "last_action": "string",
    "understat_xg": "float64",
    "freeze_frame": "object",
    "gk_dist_to_goal_line": "float64",
    "gk_lateral_offset": "float64",
    "n_defenders_in_cone": "Int64",
    "dist_to_nearest_defender": "float64",
    "n_teammates_in_cone": "Int64",
}

DEFAULT_VALUES: dict[str, Any] = {
    "shot_id": pd.NA,
    "match_id": pd.NA,
    "source": pd.NA,
    "competition": pd.NA,
    "season": pd.NA,
    "team": pd.NA,
    "player": pd.NA,
    "minute": pd.NA,
    "x": np.nan,
    "y": np.nan,
    "goal": 0,
    "technique": pd.NA,
    "situation": pd.NA,
    "body_part": pd.NA,
    "under_pressure": False,
    "first_time": False,
    "last_action": pd.NA,
    "understat_xg": np.nan,
    "freeze_frame": None,
    "gk_dist_to_goal_line": np.nan,
    "gk_lateral_offset": np.nan,
    "n_defenders_in_cone": pd.NA,
    "dist_to_nearest_defender": np.nan,
    "n_teammates_in_cone": pd.NA,
}


def empty_shots_frame() -> pd.DataFrame:
    """Return an empty DataFrame with canonical columns and dtypes."""
    frame = pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in SHOT_SCHEMA.items()})
    return frame[CANONICAL_SHOT_COLUMNS]


def shot_record_from_mapping(record: Mapping[str, Any], source: str | None = None) -> dict[str, Any]:
    """Create a canonical shot record from any mapping."""
    canonical = DEFAULT_VALUES.copy()
    canonical.update(record)
    if source is not None and _is_missing(canonical.get("source")):
        canonical["source"] = source
    return canonical


def coerce_shot_dataframe(frame: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """Coerce a DataFrame into the canonical schema with best-effort casting."""
    shots = frame.copy()

    for column, default in DEFAULT_VALUES.items():
        if column not in shots.columns:
            shots[column] = default

    if source is not None:
        shots["source"] = shots["source"].fillna(source)

    string_columns = (
        "shot_id",
        "match_id",
        "source",
        "competition",
        "season",
        "team",
        "player",
        "technique",
        "situation",
        "body_part",
        "last_action",
    )
    for column in string_columns:
        shots[column] = shots[column].astype("string")

    numeric_columns = (
        "x",
        "y",
        "understat_xg",
        "gk_dist_to_goal_line",
        "gk_lateral_offset",
        "dist_to_nearest_defender",
    )
    for column in numeric_columns:
        shots[column] = pd.to_numeric(shots[column], errors="coerce")

    integer_columns = ("minute", "goal", "n_defenders_in_cone", "n_teammates_in_cone")
    for column in integer_columns:
        shots[column] = pd.to_numeric(shots[column], errors="coerce").astype("Int64")

    for column in ("under_pressure", "first_time"):
        shots[column] = _to_boolean_series(shots[column])

    return shots[CANONICAL_SHOT_COLUMNS]


def validate_shot_dataframe(frame: pd.DataFrame) -> None:
    """Validate that a canonical shot frame contains the required columns and values."""
    missing = [column for column in CANONICAL_SHOT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing canonical shot columns: {missing}")

    if frame["shot_id"].dropna().duplicated().any():
        raise ValueError("Duplicate shot_id values detected.")

    if not frame["goal"].dropna().isin([0, 1]).all():
        raise ValueError("goal must only contain 0/1 values.")


def _to_boolean_series(series: pd.Series) -> pd.Series:
    """Convert common truthy/falsy encodings into pandas BooleanDtype."""
    return series.map(_coerce_bool).astype("boolean")


def _coerce_bool(value: Any) -> bool:
    if _is_missing(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "t"}:
        return True
    if text in {"0", "false", "no", "n", "f", ""}:
        return False
    return bool(value)


def _is_missing(value: Any) -> bool:
    try:
        return value is None or bool(pd.isna(value))
    except TypeError:
        return False
