"""Freeze-frame feature extraction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from xg_model.constants import GOAL_X, GOAL_Y, POST_LEFT_Y, POST_RIGHT_Y


def extract_freeze_frame_features(freeze_frame: Any, shot_x: float, shot_y: float) -> dict[str, Any]:
    """Extract keeper, defender, and teammate context from a freeze-frame payload."""
    players = _normalise_players(freeze_frame)
    defenders, teammates, goalkeeper = _split_players(players)

    if defenders:
        defender_distances = [
            float(np.sqrt((player["location"][0] - shot_x) ** 2 + (player["location"][1] - shot_y) ** 2))
            for player in defenders
            if _has_location(player)
        ]
        nearest_defender = min(defender_distances) if defender_distances else np.nan
    else:
        nearest_defender = np.nan

    return {
        "gk_dist_to_goal_line": GOAL_X - goalkeeper["location"][0] if goalkeeper and _has_location(goalkeeper) else np.nan,
        "gk_lateral_offset": abs(goalkeeper["location"][1] - GOAL_Y) if goalkeeper and _has_location(goalkeeper) else np.nan,
        "n_defenders_in_cone": count_players_in_cone(defenders, shot_x, shot_y),
        "dist_to_nearest_defender": nearest_defender,
        "n_teammates_in_cone": count_players_in_cone(teammates, shot_x, shot_y),
        "has_gk_data": goalkeeper is not None,
    }


def add_freeze_frame_features(
    frame: pd.DataFrame,
    freeze_frame_col: str = "freeze_frame",
    x_col: str = "x",
    y_col: str = "y",
) -> pd.DataFrame:
    """Extract freeze-frame features for every row in a shot DataFrame."""
    shots = frame.copy()
    features = shots.apply(
        lambda row: extract_freeze_frame_features(row.get(freeze_frame_col), row[x_col], row[y_col]),
        axis=1,
        result_type="expand",
    )
    for column in features.columns:
        shots[column] = features[column]
    return shots


def count_players_in_cone(players: list[dict[str, Any]], shot_x: float, shot_y: float) -> int:
    """Count players inside the shot cone from the shooter to both posts."""
    return sum(
        1
        for player in players
        if _has_location(player) and is_in_shot_cone(player["location"][0], player["location"][1], shot_x, shot_y)
    )


def is_in_shot_cone(px: float, py: float, sx: float, sy: float) -> bool:
    """Check if a point lies inside the triangle bounded by shooter and the two posts."""
    triangle = ((sx, sy), (GOAL_X, POST_LEFT_Y), (GOAL_X, POST_RIGHT_Y))
    point = (px, py)
    return _same_side(point, triangle[0], triangle[1], triangle[2])


def _same_side(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
    x, y = point
    x1, y1 = a
    x2, y2 = b
    x3, y3 = c
    denominator = ((y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3))
    if denominator == 0:
        return False

    alpha = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / denominator
    beta = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / denominator
    gamma = 1.0 - alpha - beta
    return all(value >= 0 for value in (alpha, beta, gamma))


def _split_players(players: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    defenders: list[dict[str, Any]] = []
    teammates: list[dict[str, Any]] = []
    goalkeeper: dict[str, Any] | None = None

    for player in players:
        if player.get("actor"):
            continue
        if player.get("teammate"):
            teammates.append(player)
            continue
        if player.get("keeper") or str(player.get("position", {}).get("name", "")).lower() == "goalkeeper":
            goalkeeper = player
            continue
        defenders.append(player)

    return defenders, teammates, goalkeeper


def _normalise_players(freeze_frame: Any) -> list[dict[str, Any]]:
    if isinstance(freeze_frame, np.ndarray):
        return [player for player in freeze_frame.tolist() if isinstance(player, dict)]
    if isinstance(freeze_frame, (list, tuple)):
        return [player for player in freeze_frame if isinstance(player, dict)]
    if freeze_frame is None:
        return []
    if isinstance(freeze_frame, (float, np.floating)):
        return [] if np.isnan(freeze_frame) else []
    return []


def _has_location(player: dict[str, Any]) -> bool:
    location = player.get("location")
    return isinstance(location, (list, tuple, np.ndarray)) and len(location) >= 2
