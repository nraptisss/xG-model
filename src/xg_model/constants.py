"""Pitch and geometry constants used across the project."""

from __future__ import annotations

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_X = PITCH_LENGTH
GOAL_Y = PITCH_WIDTH / 2.0

# 7.32m goal scaled to an 80-unit wide StatsBomb pitch.
GOAL_WIDTH = 7.32 * (PITCH_WIDTH / 68.0)
POST_LEFT_Y = GOAL_Y - (GOAL_WIDTH / 2.0)
POST_RIGHT_Y = GOAL_Y + (GOAL_WIDTH / 2.0)
