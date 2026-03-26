"""Metrics, calibration, and validation helpers for xG models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_xg_model(y_true: Any, y_pred_proba: Any, model_name: str = "Model") -> dict[str, float | str]:
    """Compute core shot-level evaluation metrics."""
    try:
        from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-learn is required for model evaluation.") from exc

    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred_proba, dtype=float)
    return {
        "model_name": model_name,
        "log_loss": float(log_loss(y_true_array, y_pred_array, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true_array, y_pred_array)),
        "auc_roc": float(roc_auc_score(y_true_array, y_pred_array)),
        "ece": float(expected_calibration_error(y_true_array, y_pred_array)),
        "mean_xg": float(y_pred_array.mean()),
        "actual_goal_rate": float(y_true_array.mean()),
    }


def expected_calibration_error(y_true: Any, y_pred_proba: Any, n_bins: int = 10) -> float:
    """Estimate expected calibration error from equally spaced bins."""
    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred_proba, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for left, right in zip(bins[:-1], bins[1:], strict=True):
        if right == 1.0:
            mask = (y_pred_array >= left) & (y_pred_array <= right)
        else:
            mask = (y_pred_array >= left) & (y_pred_array < right)
        if not mask.any():
            continue
        bin_weight = mask.mean()
        confidence = y_pred_array[mask].mean()
        accuracy = y_true_array[mask].mean()
        ece += abs(confidence - accuracy) * bin_weight

    return float(ece)


def plot_calibration(y_true: Any, preds_dict: dict[str, Any], n_bins: int = 10):
    """Plot calibration curves for one or more prediction sets."""
    try:
        import matplotlib.pyplot as plt
        from sklearn.calibration import calibration_curve
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib and scikit-learn are required for calibration plots.") from exc

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for name, predictions in preds_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, predictions, n_bins=n_bins)
        ax.plot(mean_pred, frac_pos, "s-", label=name)

    ax.set_xlabel("Mean predicted xG")
    ax.set_ylabel("Actual goal rate")
    ax.legend()
    ax.set_title("Calibration Curve")
    plt.tight_layout()
    return fig


def validate_season_totals(
    shots: pd.DataFrame,
    xg_col: str,
    goal_col: str = "goal",
    team_col: str = "team",
    season_col: str = "season",
) -> pd.DataFrame:
    """Aggregate season/team xG totals and compute correlation with goals."""
    summary = (
        shots.groupby([season_col, team_col], dropna=False)
        .agg(
            xg_sum=(xg_col, "sum"),
            goals=(goal_col, "sum"),
            n_shots=(goal_col, "count"),
        )
        .reset_index()
    )
    summary["pearson_r"] = summary["xg_sum"].corr(summary["goals"])
    return summary


def calibrate_predictions_isotonic(
    y_calibration: Any,
    y_pred_calibration: Any,
    y_pred_test: Any | None = None,
):
    """Fit isotonic regression and optionally transform a test prediction vector."""
    try:
        from sklearn.isotonic import IsotonicRegression
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-learn is required for isotonic calibration.") from exc

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(y_pred_calibration, y_calibration)
    if y_pred_test is None:
        return calibrator
    return calibrator.predict(y_pred_test)
