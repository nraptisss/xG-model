import pandas as pd
import pytest

from xg_model.schema import CANONICAL_SHOT_COLUMNS, coerce_shot_dataframe, validate_shot_dataframe


def test_coerce_shot_dataframe_adds_missing_columns_and_types():
    frame = pd.DataFrame(
        {
            "shot_id": ["1"],
            "match_id": [123],
            "x": [100],
            "y": [40],
            "goal": [1],
            "under_pressure": ["true"],
        }
    )

    result = coerce_shot_dataframe(frame, source="statsbomb")

    assert result.columns.tolist() == CANONICAL_SHOT_COLUMNS
    assert result.loc[0, "source"] == "statsbomb"
    assert result.loc[0, "goal"] == 1
    assert bool(result.loc[0, "under_pressure"]) is True


def test_validate_shot_dataframe_rejects_duplicate_ids():
    frame = coerce_shot_dataframe(
        pd.DataFrame(
            {
                "shot_id": ["dup", "dup"],
                "match_id": ["1", "1"],
                "goal": [0, 1],
                "x": [100.0, 101.0],
                "y": [40.0, 41.0],
            }
        )
    )

    with pytest.raises(ValueError):
        validate_shot_dataframe(frame)
