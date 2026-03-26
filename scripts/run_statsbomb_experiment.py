from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsbombpy import sb

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_model.evaluation.cv import get_cv_splits
from xg_model.evaluation.metrics import evaluate_xg_model, plot_calibration
from xg_model.features.build import FEATURE_SETS
from xg_model.ingestion.statsbomb import fetch_match_shots
from xg_model.models.baseline import build_baseline_model
from xg_model.models.xgb_model import build_xgb_model
from xg_model.pipeline import prepare_training_frame
from xg_model.utils.io import ensure_directory

XGB_LITE_OVERRIDES = {
    "n_estimators": 150,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
}

XGB_FREEZE_OVERRIDES = {
    "n_estimators": 150,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
}

ENSEMBLE_WEIGHTS = {
    "baseline": 0.5,
    "xgb_freeze": 0.5,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a StatsBomb xG experiment.")
    parser.add_argument("--competition", default="FIFA World Cup")
    parser.add_argument("--season", default="2018")
    parser.add_argument("--limit-matches", type=int, default=64)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--tag", default="statsbomb_worldcup_2018")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    raw_output = ROOT / "data" / "processed" / f"{args.tag}_shots.parquet"
    shots, metadata = load_or_fetch_shots(
        raw_output=raw_output,
        competition_name=args.competition,
        season_name=args.season,
        limit_matches=args.limit_matches,
        refresh=args.refresh,
    )
    if shots.empty:
        raise RuntimeError("No shots were loaded for the requested competition/season.")

    training = prepare_training_frame(shots, include_freeze_frame_features=True)
    training = training.loc[training["goal"].notna() & training["match_id"].notna()].reset_index(drop=True)

    baseline_preds = cross_validated_predictions(
        training,
        FEATURE_SETS["baseline"],
        model_name="baseline",
        n_splits=args.cv_splits,
    )
    lite_preds = cross_validated_predictions(
        training,
        FEATURE_SETS["lite"],
        model_name="xgb_lite",
        n_splits=args.cv_splits,
        xgb_overrides=XGB_LITE_OVERRIDES,
    )
    freeze_preds = cross_validated_predictions(
        training,
        FEATURE_SETS["xgb"],
        model_name="xgb_freeze",
        n_splits=args.cv_splits,
        xgb_overrides=XGB_FREEZE_OVERRIDES,
    )
    ensemble_preds = (
        baseline_preds * ENSEMBLE_WEIGHTS["baseline"]
        + freeze_preds * ENSEMBLE_WEIGHTS["xgb_freeze"]
    )

    y_true = training["goal"].astype(int).to_numpy()
    results = {
        "metadata": {
            **metadata,
            "n_shots": int(len(training)),
            "goal_rate": float(training["goal"].mean()),
            "freeze_frame_rows": int(training["freeze_frame"].notna().sum()),
            "keeper_rows": int(training["has_gk_data"].fillna(False).astype(bool).sum()),
        },
        "baseline": evaluate_xg_model(y_true, baseline_preds, "Baseline"),
        "xgb_lite": evaluate_xg_model(y_true, lite_preds, "XGB Lite"),
        "xgb_freeze": evaluate_xg_model(y_true, freeze_preds, "XGB Freeze"),
        "baseline_freeze_ensemble": evaluate_xg_model(y_true, ensemble_preds, "Baseline + Freeze Ensemble"),
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "xgb_settings": {
            "lite": XGB_LITE_OVERRIDES,
            "freeze": XGB_FREEZE_OVERRIDES,
            "uses_scale_pos_weight": False,
        },
    }

    metrics_path = ROOT / "outputs" / "metrics" / f"{args.tag}_metrics.json"
    ensure_directory(metrics_path.parent)
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    figure = plot_calibration(
        y_true,
        {
            "Baseline": baseline_preds,
            "XGB Lite": lite_preds,
            "XGB Freeze": freeze_preds,
            "Ensemble": ensemble_preds,
        },
        n_bins=10,
    )
    figure_path = ROOT / "outputs" / "figures" / f"{args.tag}_calibration.png"
    ensure_directory(figure_path.parent)
    figure.savefig(figure_path, dpi=150)

    print(json.dumps(results, indent=2))
    print(f"Saved raw shots to {raw_output}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved calibration figure to {figure_path}")
    return 0


def load_or_fetch_shots(
    raw_output: Path,
    competition_name: str,
    season_name: str,
    limit_matches: int,
    refresh: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if raw_output.exists() and not refresh:
        shots = pd.read_parquet(raw_output)
        metadata = {
            "competition": competition_name,
            "season": season_name,
            "limit_matches": limit_matches,
            "matches_loaded": int(shots["match_id"].nunique()),
            "selected_competitions": [],
            "used_cache": True,
        }
        print(f"Loaded cached shots from {raw_output}")
        return shots, metadata

    shots, metadata = load_shots(competition_name, season_name, limit_matches)
    ensure_directory(raw_output.parent)
    shots.to_parquet(raw_output, index=False)
    metadata["used_cache"] = False
    return shots, metadata


def load_shots(competition_name: str, season_name: str, limit_matches: int) -> tuple[pd.DataFrame, dict[str, object]]:
    competitions = sb.competitions()
    mask = competitions["competition_name"].astype(str).str.contains(competition_name, case=False, na=False)
    if season_name:
        mask &= competitions["season_name"].astype(str).str.contains(str(season_name), case=False, na=False)

    selected = competitions.loc[mask].copy()
    if selected.empty:
        available = competitions[["competition_name", "season_name"]].drop_duplicates().sort_values(["competition_name", "season_name"])
        raise RuntimeError(
            "Requested competition/season was not found. Available examples:\n"
            + available.head(20).to_string(index=False)
        )

    frames: list[pd.DataFrame] = []
    total_matches = 0
    selected_rows: list[dict[str, object]] = []
    for _, competition in selected.iterrows():
        matches = sb.matches(int(competition["competition_id"]), int(competition["season_id"]))
        match_ids = matches["match_id"].tolist()[: max(limit_matches - total_matches, 0)]
        selected_rows.append(
            {
                "competition_name": str(competition["competition_name"]),
                "season_name": str(competition["season_name"]),
                "competition_id": int(competition["competition_id"]),
                "season_id": int(competition["season_id"]),
                "n_matches_considered": len(match_ids),
            }
        )
        for match_id in match_ids:
            frames.append(
                fetch_match_shots(
                    match_id=int(match_id),
                    competition_name=str(competition["competition_name"]),
                    season_name=str(competition["season_name"]),
                )
            )
        total_matches += len(match_ids)
        if total_matches >= limit_matches:
            break

    shots = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    metadata = {
        "competition": competition_name,
        "season": season_name,
        "limit_matches": limit_matches,
        "matches_loaded": total_matches,
        "selected_competitions": selected_rows,
    }
    return shots, metadata


def cross_validated_predictions(
    training: pd.DataFrame,
    feature_columns: list[str],
    model_name: str,
    n_splits: int,
    xgb_overrides: dict[str, float] | None = None,
) -> np.ndarray:
    predictions = np.zeros(len(training), dtype=float)
    splits = get_cv_splits(training, n_splits=n_splits)

    for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
        X_train = to_numeric_matrix(training.iloc[train_idx], feature_columns)
        X_valid = to_numeric_matrix(training.iloc[valid_idx], feature_columns)
        y_train = training.iloc[train_idx]["goal"].astype(int).to_numpy()

        if model_name == "baseline":
            model = build_baseline_model()
        else:
            model = build_xgb_model(overrides=xgb_overrides)

        model.fit(X_train, y_train)
        predictions[valid_idx] = model.predict_proba(X_valid)[:, 1]
        print(
            f"{model_name} fold {fold_number}/{n_splits}: "
            f"train={len(train_idx)} valid={len(valid_idx)}"
        )

    return predictions


def to_numeric_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    matrix = frame.loc[:, feature_columns].copy()
    for column in matrix.columns:
        series = matrix[column]
        if pd.api.types.is_bool_dtype(series) or str(series.dtype) == "boolean":
            matrix[column] = series.astype(float)
        else:
            matrix[column] = pd.to_numeric(series, errors="coerce")
    return matrix.astype(float)


if __name__ == "__main__":
    raise SystemExit(main())
