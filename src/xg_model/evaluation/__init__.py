"""Evaluation helpers for xG models."""

from xg_model.evaluation.benchmark import compare_against_understat
from xg_model.evaluation.cv import get_cv_splits, season_holdout_split
from xg_model.evaluation.explain import explain_model
from xg_model.evaluation.metrics import (
    calibrate_predictions_isotonic,
    evaluate_xg_model,
    expected_calibration_error,
    plot_calibration,
    validate_season_totals,
)

__all__ = [
    "calibrate_predictions_isotonic",
    "compare_against_understat",
    "evaluate_xg_model",
    "expected_calibration_error",
    "explain_model",
    "get_cv_splits",
    "plot_calibration",
    "season_holdout_split",
    "validate_season_totals",
]
