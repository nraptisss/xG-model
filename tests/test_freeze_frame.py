import math

import numpy as np
import pandas as pd

from xg_model.features.build import build_feature_frame
from xg_model.features.freeze_frame import add_freeze_frame_features, extract_freeze_frame_features, is_in_shot_cone
from xg_model.schema import coerce_shot_dataframe


def test_extract_freeze_frame_features_counts_players_and_keeper():
    freeze_frame = [
        {"location": [118.0, 40.0], "teammate": False, "keeper": True, "position": {"name": "Goalkeeper"}},
        {"location": [110.0, 40.0], "teammate": False},
        {"location": [111.0, 41.0], "teammate": True},
        {"location": [95.0, 70.0], "teammate": False},
    ]

    features = extract_freeze_frame_features(freeze_frame, shot_x=100.0, shot_y=40.0)

    assert features["gk_dist_to_goal_line"] == 2.0
    assert features["gk_lateral_offset"] == 0.0
    assert features["n_defenders_in_cone"] == 1
    assert features["n_teammates_in_cone"] == 1
    assert math.isclose(features["dist_to_nearest_defender"], 10.0)
    assert features["has_gk_data"] is True


def test_extract_freeze_frame_features_handles_missing_payloads():
    features = extract_freeze_frame_features(np.nan, shot_x=100.0, shot_y=40.0)

    assert features["n_defenders_in_cone"] == 0
    assert features["n_teammates_in_cone"] == 0
    assert math.isnan(features["dist_to_nearest_defender"])
    assert features["has_gk_data"] is False


def test_extract_freeze_frame_features_handles_ndarray_payloads():
    freeze_frame = np.array(
        [
            {"location": np.array([118.0, 40.0]), "teammate": False, "keeper": True, "position": {"name": "Goalkeeper"}},
            {"location": np.array([110.0, 40.0]), "teammate": False},
        ],
        dtype=object,
    )

    features = extract_freeze_frame_features(freeze_frame, shot_x=100.0, shot_y=40.0)

    assert features["n_defenders_in_cone"] == 1
    assert features["has_gk_data"] is True


def test_add_freeze_frame_features_works_rowwise():
    shots = pd.DataFrame(
        {
            "x": [100.0],
            "y": [40.0],
            "freeze_frame": [[{"location": [110.0, 40.0], "teammate": False}]],
        }
    )
    features = add_freeze_frame_features(shots)

    assert features.loc[0, "n_defenders_in_cone"] == 1
    assert math.isclose(features.loc[0, "dist_to_nearest_defender"], 10.0)


def test_build_feature_frame_does_not_duplicate_freeze_frame_columns():
    shots = coerce_shot_dataframe(
        pd.DataFrame(
            {
                "shot_id": ["1"],
                "match_id": ["m1"],
                "x": [100.0],
                "y": [40.0],
                "goal": [0],
                "freeze_frame": [[{"location": [110.0, 40.0], "teammate": False}]],
            }
        )
    )

    features = build_feature_frame(shots)

    assert features.columns.tolist().count("n_defenders_in_cone") == 1
    assert features.columns.tolist().count("gk_dist_to_goal_line") == 1


def test_is_in_shot_cone_distinguishes_inside_and_outside_points():
    assert is_in_shot_cone(110.0, 40.0, 100.0, 40.0)
    assert not is_in_shot_cone(100.0, 65.0, 100.0, 40.0)
