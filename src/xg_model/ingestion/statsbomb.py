"""StatsBomb Open Data ingestion helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from xg_model.schema import coerce_shot_dataframe, empty_shots_frame
from xg_model.utils.io import save_dataframe


def get_all_shots(
    competition_filter: Iterable[str] | None = None,
    limit_matches: int | None = None,
) -> pd.DataFrame:
    """Pull shots from every available StatsBomb Open Data match."""
    sb = _get_statsbomb_client()
    competitions = sb.competitions()
    frames: list[pd.DataFrame] = []

    allowed = {name.lower() for name in competition_filter} if competition_filter else None
    for _, competition in competitions.iterrows():
        competition_name = str(competition["competition_name"])
        if allowed and competition_name.lower() not in allowed:
            continue

        matches = sb.matches(
            competition_id=int(competition["competition_id"]),
            season_id=int(competition["season_id"]),
        )
        match_ids = matches["match_id"].tolist()
        if limit_matches is not None:
            match_ids = match_ids[:limit_matches]

        for match_id in match_ids:
            frames.append(
                fetch_match_shots(
                    match_id=int(match_id),
                    competition_name=competition_name,
                    season_name=str(competition["season_name"]),
                )
            )

    if not frames:
        return empty_shots_frame()
    return pd.concat(frames, ignore_index=True)


def fetch_match_shots(
    match_id: int,
    competition_name: str | None = None,
    season_name: str | None = None,
) -> pd.DataFrame:
    """Fetch and normalise StatsBomb shot events for one match."""
    sb = _get_statsbomb_client()
    events = sb.events(match_id=match_id)
    if events.empty:
        return empty_shots_frame()

    type_series = events.get("type", pd.Series(index=events.index, dtype="object")).astype("string")
    shots = events.loc[type_series.str.lower() == "shot"].copy()
    if shots.empty:
        return empty_shots_frame()

    coords = shots.get("location", pd.Series([None] * len(shots), index=shots.index)).apply(_split_location)
    normalised = pd.DataFrame(
        {
            "shot_id": shots.get("id", shots.index.astype("string")).astype("string"),
            "match_id": str(match_id),
            "source": "statsbomb",
            "competition": competition_name,
            "season": season_name,
            "team": shots.get("team", pd.Series([pd.NA] * len(shots), index=shots.index)),
            "player": shots.get("player", pd.Series([pd.NA] * len(shots), index=shots.index)),
            "minute": shots.get("minute", pd.Series([pd.NA] * len(shots), index=shots.index)),
            "x": coords.str[0],
            "y": coords.str[1],
            "goal": shots.get("shot_outcome", pd.Series([""] * len(shots), index=shots.index)).map(_is_goal),
            "technique": shots.get("shot_technique", pd.Series([pd.NA] * len(shots), index=shots.index)).map(_slugify),
            "situation": shots.get("shot_type", pd.Series([pd.NA] * len(shots), index=shots.index)).map(_normalise_situation),
            "body_part": shots.get("shot_body_part", pd.Series([pd.NA] * len(shots), index=shots.index)).map(_slugify),
            "under_pressure": shots.get("under_pressure", pd.Series([False] * len(shots), index=shots.index)),
            "first_time": shots.get("shot_first_time", pd.Series([False] * len(shots), index=shots.index)),
            "last_action": pd.Series([pd.NA] * len(shots), index=shots.index),
            "understat_xg": np.nan,
            "freeze_frame": shots.get("shot_freeze_frame", pd.Series([None] * len(shots), index=shots.index)),
        }
    )
    return coerce_shot_dataframe(normalised, source="statsbomb")


def get_freeze_frames(match_id: int) -> pd.DataFrame:
    """Pull raw freeze frames for a specific match."""
    sb = _get_statsbomb_client()
    return sb.frames(match_id=match_id)


def save_open_data_shots(
    output_path: str,
    competition_filter: Iterable[str] | None = None,
    limit_matches: int | None = None,
) -> pd.DataFrame:
    """Fetch StatsBomb shots and persist them to disk."""
    shots = get_all_shots(competition_filter=competition_filter, limit_matches=limit_matches)
    save_dataframe(shots, output_path)
    return shots


def _get_statsbomb_client():
    try:
        from statsbombpy import sb
    except ImportError as exc:  # pragma: no cover
        raise ImportError("statsbombpy is required for StatsBomb ingestion.") from exc
    return sb


def _split_location(location: Any) -> tuple[float, float]:
    if isinstance(location, (list, tuple)) and len(location) >= 2:
        return float(location[0]), float(location[1])
    return np.nan, np.nan


def _slugify(value: Any) -> str | Any:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NA
    text = str(value).strip().lower().replace("-", " ")
    return "_".join(text.split())


def _normalise_situation(value: Any) -> str | Any:
    slug = _slugify(value)
    if slug is pd.NA:
        return pd.NA
    mapping = {
        "open_play": "open_play",
        "penalty": "penalty",
        "free_kick": "free_kick",
        "corner": "corner",
    }
    return mapping.get(str(slug), "set_piece")


def _is_goal(value: Any) -> int:
    return int(str(value).strip().lower() == "goal")
