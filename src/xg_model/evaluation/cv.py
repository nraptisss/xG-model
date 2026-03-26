"""Cross-validation helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd


def get_cv_splits(
    shots: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "match_id",
    target_col: str = "goal",
) -> list[tuple[Any, Any]]:
    """GroupKFold splits that avoid leakage across matches."""
    try:
        from sklearn.model_selection import GroupKFold
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-learn is required for cross-validation.") from exc

    gkf = GroupKFold(n_splits=n_splits)
    groups = shots[group_col]
    return list(gkf.split(shots, shots[target_col], groups))


def season_holdout_split(
    shots: pd.DataFrame,
    train_seasons: Iterable[str],
    test_seasons: Iterable[str],
    season_col: str = "season",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a shot frame into explicit train/test season partitions."""
    train_set = {str(season) for season in train_seasons}
    test_set = {str(season) for season in test_seasons}

    season_values = shots[season_col].astype("string")
    train_frame = shots.loc[season_values.isin(train_set)].copy()
    test_frame = shots.loc[season_values.isin(test_set)].copy()
    return train_frame, test_frame
