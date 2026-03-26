from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_model.evaluation.metrics import evaluate_xg_model, plot_calibration
from xg_model.models.ensemble import optimise_weights
from xg_model.pipeline import prepare_training_frame
from xg_model.features.build import FEATURE_SETS
from xg_model.models.baseline import build_baseline_model
from xg_model.models.xgb_model import build_xgb_model
from xg_model.utils.io import ensure_directory

DATA_PATH = ROOT / 'data' / 'processed' / 'statsbomb_modern_male_senior_2015plus_shots.parquet'
METRICS_PATH = ROOT / 'outputs' / 'metrics' / 'statsbomb_modern_male_senior_holdout.json'
FIGURE_PATH = ROOT / 'outputs' / 'figures' / 'statsbomb_modern_male_senior_holdout_calibration.png'

XGB_FREEZE_OVERRIDES = {
    'n_estimators': 150,
    'max_depth': 3,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.7,
}

TRAIN_END_YEAR = 2019
VALID_START_YEAR = 2020
VALID_END_YEAR = 2021
TEST_START_YEAR = 2022


def main() -> int:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f'Expanded dataset not found: {DATA_PATH}')

    shots = pd.read_parquet(DATA_PATH)
    shots = prepare_training_frame(shots, include_freeze_frame_features=True)
    shots = shots.loc[shots['goal'].notna() & shots['match_id'].notna()].reset_index(drop=True)
    shots['season_end_year'] = shots['season'].map(season_end_year)

    train = shots.loc[shots['season_end_year'].le(TRAIN_END_YEAR)].copy()
    valid = shots.loc[shots['season_end_year'].between(VALID_START_YEAR, VALID_END_YEAR)].copy()
    test = shots.loc[shots['season_end_year'].ge(TEST_START_YEAR)].copy()

    if train.empty or valid.empty or test.empty:
        raise RuntimeError('Train/validation/test split is empty; dataset coverage is insufficient.')

    baseline_model = build_baseline_model()
    baseline_model.fit(to_numeric_matrix(train, FEATURE_SETS['baseline']), train['goal'].astype(int))
    baseline_valid = baseline_model.predict_proba(to_numeric_matrix(valid, FEATURE_SETS['baseline']))[:, 1]

    freeze_model = build_xgb_model(overrides=XGB_FREEZE_OVERRIDES)
    freeze_model.fit(to_numeric_matrix(train, FEATURE_SETS['xgb']), train['goal'].astype(int))
    freeze_valid = freeze_model.predict_proba(to_numeric_matrix(valid, FEATURE_SETS['xgb']))[:, 1]

    weight_search = optimise_weights(
        {
            'baseline': baseline_valid,
            'freeze': freeze_valid,
        },
        valid['goal'].astype(int).to_numpy(),
        step=0.05,
    )

    refit = pd.concat([train, valid], ignore_index=True)

    baseline_model = build_baseline_model()
    baseline_model.fit(to_numeric_matrix(refit, FEATURE_SETS['baseline']), refit['goal'].astype(int))
    baseline_test = baseline_model.predict_proba(to_numeric_matrix(test, FEATURE_SETS['baseline']))[:, 1]

    freeze_model = build_xgb_model(overrides=XGB_FREEZE_OVERRIDES)
    freeze_model.fit(to_numeric_matrix(refit, FEATURE_SETS['xgb']), refit['goal'].astype(int))
    freeze_test = freeze_model.predict_proba(to_numeric_matrix(test, FEATURE_SETS['xgb']))[:, 1]

    ensemble_test = (
        baseline_test * float(weight_search['weights']['baseline'])
        + freeze_test * float(weight_search['weights']['freeze'])
    )

    y_test = test['goal'].astype(int).to_numpy()
    penalty_mask = test['is_penalty'].fillna(False).to_numpy(dtype=bool)

    bootstrap = bootstrap_match_differences(
        match_ids=test['match_id'].astype(str).to_numpy(),
        y_true=y_test,
        baseline_preds=baseline_test,
        ensemble_preds=ensemble_test,
    )

    results = {
        'split': {
            'train_end_year': TRAIN_END_YEAR,
            'validation_years': [VALID_START_YEAR, VALID_END_YEAR],
            'test_start_year': TEST_START_YEAR,
        },
        'counts': {
            'train_shots': int(len(train)),
            'train_goals': int(train['goal'].sum()),
            'validation_shots': int(len(valid)),
            'validation_goals': int(valid['goal'].sum()),
            'test_shots': int(len(test)),
            'test_goals': int(test['goal'].sum()),
            'test_matches': int(test['match_id'].nunique()),
            'test_penalties': int(penalty_mask.sum()),
            'test_non_penalty_shots': int((~penalty_mask).sum()),
        },
        'validation_weight_search': {
            'weights': {key: float(value) for key, value in weight_search['weights'].items()},
            'validation_log_loss': float(weight_search['log_loss']),
        },
        'baseline_test': evaluate_xg_model(y_test, baseline_test, 'Baseline'),
        'freeze_test': evaluate_xg_model(y_test, freeze_test, 'Freeze'),
        'ensemble_test': evaluate_xg_model(y_test, ensemble_test, 'Ensemble'),
        'baseline_test_non_penalty': evaluate_xg_model(y_test[~penalty_mask], baseline_test[~penalty_mask], 'Baseline Non-Penalty'),
        'freeze_test_non_penalty': evaluate_xg_model(y_test[~penalty_mask], freeze_test[~penalty_mask], 'Freeze Non-Penalty'),
        'ensemble_test_non_penalty': evaluate_xg_model(y_test[~penalty_mask], ensemble_test[~penalty_mask], 'Ensemble Non-Penalty'),
        'bootstrap_match_level': bootstrap,
        'xgb_freeze_settings': XGB_FREEZE_OVERRIDES,
    }

    ensure_directory(METRICS_PATH.parent)
    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding='utf-8')

    figure = plot_calibration(
        y_test,
        {
            'Baseline': baseline_test,
            'Freeze': freeze_test,
            'Ensemble': ensemble_test,
        },
        n_bins=10,
    )
    ensure_directory(FIGURE_PATH.parent)
    figure.savefig(FIGURE_PATH, dpi=150)

    print(json.dumps(results, indent=2))
    print(f'Saved metrics to {METRICS_PATH}')
    print(f'Saved calibration figure to {FIGURE_PATH}')
    return 0


def to_numeric_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    matrix = frame.loc[:, feature_columns].copy()
    for column in matrix.columns:
        series = matrix[column]
        if pd.api.types.is_bool_dtype(series) or str(series.dtype) == 'boolean':
            matrix[column] = series.astype(float)
        else:
            matrix[column] = pd.to_numeric(series, errors='coerce')
    return matrix.astype(float)


def season_end_year(value: str) -> int | None:
    text = str(value)
    if '/' in text:
        trailing = text.split('/')[-1]
        try:
            return 2000 + int(trailing) if len(trailing) == 2 else int(trailing)
        except ValueError:
            return None
    try:
        return int(text)
    except ValueError:
        return None


def bootstrap_match_differences(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    baseline_preds: np.ndarray,
    ensemble_preds: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    unique_matches = np.unique(match_ids)
    rng = np.random.default_rng(seed)
    logloss_diffs: list[float] = []
    brier_diffs: list[float] = []

    for _ in range(n_bootstrap):
        sampled_matches = rng.choice(unique_matches, size=len(unique_matches), replace=True)
        indexer: list[int] = []
        for match_id in sampled_matches:
            indexer.extend(np.where(match_ids == match_id)[0].tolist())
        sampled_indexer = np.array(indexer, dtype=int)

        y_sample = y_true[sampled_indexer]
        baseline_sample = baseline_preds[sampled_indexer]
        ensemble_sample = ensemble_preds[sampled_indexer]
        logloss_diffs.append(binary_log_loss(y_sample, baseline_sample) - binary_log_loss(y_sample, ensemble_sample))
        brier_diffs.append(brier_score(y_sample, baseline_sample) - brier_score(y_sample, ensemble_sample))

    return {
        'n_bootstrap': int(n_bootstrap),
        'logloss_diff_mean': float(np.mean(logloss_diffs)),
        'logloss_diff_ci_2_5': float(np.quantile(logloss_diffs, 0.025)),
        'logloss_diff_ci_97_5': float(np.quantile(logloss_diffs, 0.975)),
        'brier_diff_mean': float(np.mean(brier_diffs)),
        'brier_diff_ci_2_5': float(np.quantile(brier_diffs, 0.025)),
        'brier_diff_ci_97_5': float(np.quantile(brier_diffs, 0.975)),
    }


def binary_log_loss(y_true: np.ndarray, predictions: np.ndarray) -> float:
    probs = np.clip(np.asarray(predictions, dtype=float), 1e-8, 1.0 - 1e-8)
    target = np.asarray(y_true, dtype=float)
    return float(-(target * np.log(probs) + (1.0 - target) * np.log(1.0 - probs)).mean())


def brier_score(y_true: np.ndarray, predictions: np.ndarray) -> float:
    target = np.asarray(y_true, dtype=float)
    probs = np.asarray(predictions, dtype=float)
    return float(np.mean((target - probs) ** 2))


if __name__ == '__main__':
    raise SystemExit(main())
