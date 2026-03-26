import pandas as pd

from xg_model.constants import GOAL_Y
from xg_model.features.spatial import add_spatial_features, angle_to_goal, distance_to_goal, distance_to_near_post, is_central


def test_scalar_spatial_features_behave_sensibly():
    central_angle = angle_to_goal(108.0, GOAL_Y)
    wide_angle = angle_to_goal(108.0, GOAL_Y + 18.0)

    assert central_angle > wide_angle
    assert distance_to_goal(120.0, GOAL_Y) == 0.0
    assert is_central(GOAL_Y)
    assert distance_to_near_post(108.0, GOAL_Y) > 0.0


def test_add_spatial_features_adds_expected_columns():
    shots = pd.DataFrame({"x": [108.0, 96.0], "y": [40.0, 55.0]})
    features = add_spatial_features(shots)

    assert {"distance_to_goal", "angle_to_goal", "is_central", "distance_near_post"}.issubset(features.columns)
    assert features.loc[0, "angle_to_goal"] > features.loc[1, "angle_to_goal"]
