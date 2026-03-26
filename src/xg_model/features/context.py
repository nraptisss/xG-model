"""Shot context feature engineering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd


def encode_shot_context(shot: Mapping[str, Any]) -> dict[str, Any]:
    """Encode common shot-context features from a single record."""
    body_part = _text(shot.get("body_part"))
    technique = _text(shot.get("technique") or shot.get("shot_technique"))
    situation = _text(shot.get("situation") or shot.get("shot_type"))
    last_action = _text(shot.get("last_action"))
    minute = _int_or_default(shot.get("minute"), default=45)
    return {
        "is_header": body_part == "head",
        "is_volley": "volley" in technique,
        "is_penalty": situation == "penalty",
        "is_set_piece": situation in {"free_kick", "corner", "set_piece"},
        "under_pressure": bool(shot.get("under_pressure", False)),
        "is_first_touch": bool(shot.get("first_time", False)),
        "follows_cross": last_action in {"cross", "head_pass", "cutback"},
        "is_rebound": last_action in {"save", "rebound"},
        "minute": minute,
        "is_second_half": minute >= 45,
        "is_extra_time": minute >= 90,
    }


def add_context_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add context features to a shot DataFrame."""
    shots = frame.copy()
    body_part = shots.get("body_part", pd.Series([pd.NA] * len(shots), index=shots.index)).astype("string").str.lower()
    technique = shots.get("technique", pd.Series([pd.NA] * len(shots), index=shots.index)).astype("string").str.lower()
    situation = shots.get("situation", pd.Series([pd.NA] * len(shots), index=shots.index)).astype("string").str.lower()
    last_action = shots.get("last_action", pd.Series([pd.NA] * len(shots), index=shots.index)).astype("string").str.lower()
    minute = pd.to_numeric(shots.get("minute", 45), errors="coerce").fillna(45)

    shots["is_header"] = body_part.eq("head")
    shots["is_volley"] = technique.fillna("").str.contains("volley")
    shots["is_penalty"] = situation.eq("penalty")
    shots["is_set_piece"] = situation.isin(["free_kick", "corner", "set_piece"])
    shots["under_pressure"] = shots.get("under_pressure", False).fillna(False).astype(bool)
    shots["is_first_touch"] = shots.get("first_time", False).fillna(False).astype(bool)
    shots["follows_cross"] = last_action.isin(["cross", "head_pass", "cutback"])
    shots["is_rebound"] = last_action.isin(["save", "rebound"])
    shots["minute"] = minute.astype(int)
    shots["is_second_half"] = minute >= 45
    shots["is_extra_time"] = minute >= 90
    return shots


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", " ")
    return "_".join(text.split())


def _int_or_default(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
