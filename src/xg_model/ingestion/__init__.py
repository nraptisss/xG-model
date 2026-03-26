"""Ingestion adapters for supported public data sources."""

from xg_model.ingestion.fbref import get_player_shooting, get_team_shooting
from xg_model.ingestion.openfootball import load_openfootball_results
from xg_model.ingestion.statsbomb import get_all_shots as get_statsbomb_shots
from xg_model.ingestion.understat import get_league_shots_sync as get_understat_shots

__all__ = [
    "get_player_shooting",
    "get_team_shooting",
    "get_statsbomb_shots",
    "get_understat_shots",
    "load_openfootball_results",
]
