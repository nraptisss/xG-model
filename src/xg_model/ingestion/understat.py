"""Understat ingestion helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from xg_model.constants import PITCH_LENGTH, PITCH_WIDTH
from xg_model.schema import coerce_shot_dataframe


async def get_league_shots(league: str, season: int) -> pd.DataFrame:
    """Fetch and normalise all shots for a league/season from Understat."""
    Understat, aiohttp = _get_understat_dependencies()

    async with aiohttp.ClientSession() as session:
        understat = Understat(session)
        matches = await understat.get_league_results(league, season)
        all_shots: list[dict[str, Any]] = []
        for match in matches:
            shots = await understat.get_match_shots(match["id"])
            all_shots.extend(shots.get("h", []))
            all_shots.extend(shots.get("a", []))
    return normalise_understat_shots(all_shots, league=league, season=season)


async def get_many_league_shots(league_seasons: Iterable[tuple[str, int]]) -> pd.DataFrame:
    """Fetch multiple league/season combinations and concatenate the results."""
    frames = [await get_league_shots(league, season) for league, season in league_seasons]
    return pd.concat(frames, ignore_index=True) if frames else coerce_shot_dataframe(pd.DataFrame())


def get_league_shots_sync(league: str, season: int) -> pd.DataFrame:
    """Synchronous wrapper for environments that are not already running an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(get_league_shots(league, season))
    raise RuntimeError("Use the async get_league_shots function when an event loop is already running.")


def normalise_understat_shots(shots: list[dict[str, Any]], league: str, season: int) -> pd.DataFrame:
    """Map raw Understat shot payloads into the canonical schema."""
    records: list[dict[str, Any]] = []
    for index, shot in enumerate(shots):
        records.append(
            {
                "shot_id": str(shot.get("id", f"{league}-{season}-{index}")),
                "match_id": str(shot.get("match_id", shot.get("id", f"{league}-{season}-{index}"))),
                "source": "understat",
                "competition": league,
                "season": str(season),
                "team": shot.get("team") or _infer_team_name(shot),
                "player": shot.get("player"),
                "minute": shot.get("minute"),
                "x": _scale_coordinate(shot.get("X"), PITCH_LENGTH),
                "y": _scale_coordinate(shot.get("Y"), PITCH_WIDTH),
                "goal": int(str(shot.get("result", "")).strip().lower() == "goal"),
                "technique": _slugify(shot.get("shotType")),
                "situation": _normalise_situation(shot.get("situation")),
                "body_part": _body_part_from_shot_type(shot.get("shotType")),
                "under_pressure": False,
                "first_time": False,
                "last_action": _slugify(shot.get("lastAction")),
                "understat_xg": _to_float(shot.get("xG")),
                "freeze_frame": None,
            }
        )
    return coerce_shot_dataframe(pd.DataFrame.from_records(records), source="understat")


def _get_understat_dependencies():
    try:
        import aiohttp
        from understat import Understat
    except ImportError as exc:  # pragma: no cover
        raise ImportError("understat and aiohttp are required for Understat ingestion.") from exc
    return Understat, aiohttp


def _infer_team_name(shot: dict[str, Any]) -> Any:
    side = shot.get("h_a")
    if side == "h":
        return shot.get("h_team")
    if side == "a":
        return shot.get("a_team")
    return shot.get("h_team") or shot.get("a_team")


def _scale_coordinate(value: Any, scale: float) -> float:
    try:
        return float(value) * scale
    except (TypeError, ValueError):
        return np.nan


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _slugify(value: Any) -> Any:
    if value in (None, ""):
        return pd.NA
    return "_".join(str(value).strip().lower().replace("-", " ").split())


def _normalise_situation(value: Any) -> Any:
    slug = _slugify(value)
    if slug is pd.NA:
        return pd.NA
    mapping = {
        "open_play": "open_play",
        "penalty": "penalty",
        "direct_free_kick": "free_kick",
        "free_kick": "free_kick",
        "from_corner": "corner",
        "corner": "corner",
    }
    return mapping.get(str(slug), str(slug))


def _body_part_from_shot_type(shot_type: Any) -> Any:
    slug = _slugify(shot_type)
    if slug is pd.NA:
        return pd.NA
    if "head" in str(slug):
        return "head"
    if "foot" in str(slug):
        return "foot"
    return str(slug)
