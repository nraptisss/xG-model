"""High-level dataset preparation helpers."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from xg_model.features.build import build_feature_frame
from xg_model.schema import coerce_shot_dataframe, validate_shot_dataframe


def prepare_training_frame(
    shots: pd.DataFrame,
    include_freeze_frame_features: bool = True,
) -> pd.DataFrame:
    """Coerce, validate, and enrich a shot dataset for training."""
    canonical = coerce_shot_dataframe(shots)
    validate_shot_dataframe(canonical)
    return build_feature_frame(canonical, include_freeze_frame_features=include_freeze_frame_features)


def split_features_target(
    shots: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str = "goal",
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a training frame into features and target."""
    training_frame = shots.copy()
    return training_frame.loc[:, list(feature_columns)], training_frame[target_column]
