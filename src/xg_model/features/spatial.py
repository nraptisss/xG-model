"""Core spatial xG features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xg_model.constants import GOAL_X, GOAL_Y, POST_LEFT_Y, POST_RIGHT_Y


def distance_to_goal(x: float, y: float) -> float:
    """Euclidean distance from shot location to the centre of goal."""
    return float(np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2))


def angle_to_goal(x: float, y: float) -> float:
    """Angle subtended by the two posts from the shot location in degrees."""
    dx = GOAL_X - x
    dy_left = POST_LEFT_Y - y
    dy_right = POST_RIGHT_Y - y
    angle_left = np.arctan2(dy_left, dx)
    angle_right = np.arctan2(dy_right, dx)
    return float(np.degrees(np.abs(angle_left - angle_right)))


def is_central(y: float, threshold: float = 10.0) -> bool:
    """Return whether the shot is inside a configurable central channel."""
    return bool(abs(y - GOAL_Y) < threshold)


def distance_to_near_post(x: float, y: float) -> float:
    """Distance from the shooter to the nearer goal post."""
    near_post_y = POST_LEFT_Y if y < GOAL_Y else POST_RIGHT_Y
    return float(np.sqrt((GOAL_X - x) ** 2 + (near_post_y - y) ** 2))


def add_spatial_features(frame: pd.DataFrame, threshold: float = 10.0) -> pd.DataFrame:
    """Add vectorised spatial features to a shot DataFrame."""
    shots = frame.copy()
    dx = GOAL_X - shots["x"].astype(float)
    dy_goal = GOAL_Y - shots["y"].astype(float)
    dy_left = POST_LEFT_Y - shots["y"].astype(float)
    dy_right = POST_RIGHT_Y - shots["y"].astype(float)

    shots["distance_to_goal"] = np.sqrt(dx**2 + dy_goal**2)
    shots["angle_to_goal"] = np.degrees(np.abs(np.arctan2(dy_left, dx) - np.arctan2(dy_right, dx)))
    shots["is_central"] = (shots["y"].astype(float) - GOAL_Y).abs() < threshold
    shots["distance_near_post"] = np.where(
        shots["y"].astype(float) < GOAL_Y,
        np.sqrt(dx**2 + dy_left**2),
        np.sqrt(dx**2 + dy_right**2),
    )
    return shots
