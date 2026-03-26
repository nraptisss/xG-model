"""Feature matrix construction for training and inference."""

from __future__ import annotations

import pandas as pd

from xg_model.features.context import add_context_features
from xg_model.features.freeze_frame import add_freeze_frame_features
from xg_model.features.spatial import add_spatial_features
from xg_model.schema import coerce_shot_dataframe

SPATIAL_FEATURES = [
    "distance_to_goal",
    "angle_to_goal",
    "is_central",
    "distance_near_post",
    "x",
    "y",
    "x_squared",
    "y_squared",
]

CONTEXT_FEATURES = [
    "is_header",
    "is_volley",
    "is_penalty",
    "is_set_piece",
    "under_pressure",
    "is_first_touch",
    "follows_cross",
    "is_rebound",
    "minute",
    "is_second_half",
    "is_extra_time",
]

FREEZE_FRAME_FEATURES = [
    "gk_dist_to_goal_line",
    "gk_lateral_offset",
    "n_defenders_in_cone",
    "dist_to_nearest_defender",
    "n_teammates_in_cone",
    "has_gk_data",
]

FEATURE_SETS = {
    "baseline": ["distance_to_goal", "angle_to_goal", "is_header", "is_penalty"],
    "xgb": SPATIAL_FEATURES + CONTEXT_FEATURES + FREEZE_FRAME_FEATURES,
    "lite": SPATIAL_FEATURES + CONTEXT_FEATURES,
    "deep_tabular": SPATIAL_FEATURES + CONTEXT_FEATURES,
}


def build_feature_frame(
    shots: pd.DataFrame,
    include_freeze_frame_features: bool = True,
) -> pd.DataFrame:
    """Build a training-ready feature DataFrame from canonical shots."""
    frame = coerce_shot_dataframe(shots)
    frame = add_spatial_features(frame)
    frame["x_squared"] = frame["x"] ** 2
    frame["y_squared"] = frame["y"] ** 2
    frame = add_context_features(frame)

    if include_freeze_frame_features:
        frame = add_freeze_frame_features(frame)
    else:
        for column in FREEZE_FRAME_FEATURES:
            if column not in frame.columns:
                frame[column] = pd.NA

    return frame


def get_training_columns(model_name: str = "xgb") -> list[str]:
    """Return the configured feature list for a given model name."""
    if model_name not in FEATURE_SETS:
        raise KeyError(f"Unknown model feature set: {model_name}")
    return FEATURE_SETS[model_name]
