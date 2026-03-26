"""FBref ingestion helpers via soccerdata."""

from __future__ import annotations

import pandas as pd


def get_team_shooting(league: str, season: str) -> pd.DataFrame:
    """Load team shooting stats for a league and season from FBref."""
    sd = _get_soccerdata_module()
    fbref = sd.FBref(leagues=league, seasons=season)
    return fbref.read_team_season_stats("shooting")


def get_player_shooting(league: str, season: str) -> pd.DataFrame:
    """Load player shooting stats for a league and season from FBref."""
    sd = _get_soccerdata_module()
    fbref = sd.FBref(leagues=league, seasons=season)
    return fbref.read_player_season_stats("shooting")


def _get_soccerdata_module():
    try:
        import soccerdata as sd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("soccerdata is required for FBref ingestion.") from exc
    return sd
