import pandas as pd

from xg_model.features.context import add_context_features, encode_shot_context


def test_encode_shot_context_flags_expected_cases():
    features = encode_shot_context(
        {
            "body_part": "head",
            "technique": "half_volley",
            "situation": "free_kick",
            "last_action": "cross",
            "under_pressure": True,
            "first_time": True,
            "minute": 92,
        }
    )

    assert features["is_header"] is True
    assert features["is_volley"] is True
    assert features["is_set_piece"] is True
    assert features["follows_cross"] is True
    assert features["is_extra_time"] is True


def test_add_context_features_vectorises_flags():
    shots = pd.DataFrame(
        {
            "body_part": ["head", "foot"],
            "technique": ["volley", "normal"],
            "situation": ["penalty", "open_play"],
            "last_action": ["save", "cross"],
            "under_pressure": [True, False],
            "first_time": [False, True],
            "minute": [12, 50],
        }
    )

    features = add_context_features(shots)

    assert features.loc[0, "is_penalty"]
    assert features.loc[0, "is_rebound"]
    assert features.loc[1, "follows_cross"]
    assert features.loc[1, "is_second_half"]
