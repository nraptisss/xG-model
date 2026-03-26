from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from statsbombpy import sb

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_model.evaluation.metrics import evaluate_xg_model
from xg_model.features.build import FEATURE_SETS
from xg_model.ingestion.statsbomb import fetch_match_shots
from xg_model.models.baseline import build_baseline_model
from xg_model.models.xgb_model import build_xgb_model
from xg_model.pipeline import prepare_training_frame
from xg_model.utils.io import ensure_directory

XGB_FREEZE_OVERRIDES = {
    'n_estimators': 150,
    'max_depth': 3,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.7,
}


def load_world_cup(season: str) -> pd.DataFrame:
    out = ROOT / 'data' / 'processed' / f'statsbomb_worldcup_{season}_shots.parquet'
    if out.exists():
        print(f'Loaded cached {season} shots from {out}')
        return pd.read_parquet(out)

    competitions = sb.competitions()
    selected = competitions.loc[
        competitions['competition_name'].astype(str).str.contains('FIFA World Cup', case=False, na=False)
        & competitions['season_name'].astype(str).str.contains(str(season), case=False, na=False)
    ]
    if selected.empty:
        raise RuntimeError(f'No World Cup season {season} found in StatsBomb open data.')

    frames = []
    for _, competition in selected.iterrows():
        matches = sb.matches(int(competition['competition_id']), int(competition['season_id']))
        for match_id in matches['match_id'].tolist():
            frames.append(fetch_match_shots(int(match_id), 'FIFA World Cup', str(season)))
    shots = pd.concat(frames, ignore_index=True)
    ensure_directory(out.parent)
    shots.to_parquet(out, index=False)
    print(f'Saved {season} shots to {out}')
    return shots


def to_numeric_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    matrix = frame.loc[:, feature_columns].copy()
    for column in matrix.columns:
        series = matrix[column]
        if pd.api.types.is_bool_dtype(series) or str(series.dtype) == 'boolean':
            matrix[column] = series.astype(float)
        else:
            matrix[column] = pd.to_numeric(series, errors='coerce')
    return matrix.astype(float)


def main() -> int:
    train_shots = prepare_training_frame(load_world_cup('2018'), include_freeze_frame_features=True)
    test_shots = prepare_training_frame(load_world_cup('2022'), include_freeze_frame_features=True)

    train_shots = train_shots.loc[train_shots['goal'].notna() & train_shots['match_id'].notna()].reset_index(drop=True)
    test_shots = test_shots.loc[test_shots['goal'].notna() & test_shots['match_id'].notna()].reset_index(drop=True)

    y_train = train_shots['goal'].astype(int)
    y_test = test_shots['goal'].astype(int)

    baseline = build_baseline_model()
    baseline.fit(to_numeric_matrix(train_shots, FEATURE_SETS['baseline']), y_train)
    baseline_preds = baseline.predict_proba(to_numeric_matrix(test_shots, FEATURE_SETS['baseline']))[:, 1]

    freeze = build_xgb_model(overrides=XGB_FREEZE_OVERRIDES)
    freeze.fit(to_numeric_matrix(train_shots, FEATURE_SETS['xgb']), y_train)
    freeze_preds = freeze.predict_proba(to_numeric_matrix(test_shots, FEATURE_SETS['xgb']))[:, 1]

    ensemble_preds = 0.5 * baseline_preds + 0.5 * freeze_preds

    results = {
        'train': {
            'season': '2018',
            'shots': int(len(train_shots)),
            'goals': int(y_train.sum()),
            'goal_rate': float(y_train.mean()),
        },
        'test': {
            'season': '2022',
            'shots': int(len(test_shots)),
            'goals': int(y_test.sum()),
            'goal_rate': float(y_test.mean()),
        },
        'baseline': evaluate_xg_model(y_test, baseline_preds, 'Baseline 2018->2022'),
        'freeze': evaluate_xg_model(y_test, freeze_preds, 'Freeze 2018->2022'),
        'ensemble': evaluate_xg_model(y_test, ensemble_preds, 'Ensemble 2018->2022'),
    }

    out = ROOT / 'outputs' / 'metrics' / 'worldcup_2018_train_2022_test.json'
    out.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
    print(f'Saved holdout metrics to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
