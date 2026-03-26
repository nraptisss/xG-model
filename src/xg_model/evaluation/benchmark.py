"""Benchmark helpers against public xG references."""

from __future__ import annotations

import pandas as pd

from xg_model.evaluation.metrics import evaluate_xg_model


def compare_against_understat(shots_with_your_xg: pd.DataFrame) -> dict[str, dict[str, float | str]]:
    """Compare shot-level metrics against Understat's published xG."""
    required_columns = {"goal", "your_xg", "understat_xg"}
    missing = required_columns.difference(shots_with_your_xg.columns)
    if missing:
        raise ValueError(f"Missing benchmark columns: {sorted(missing)}")

    y_true = shots_with_your_xg["goal"]
    your_metrics = evaluate_xg_model(y_true, shots_with_your_xg["your_xg"], "Your Model")
    understat_metrics = evaluate_xg_model(y_true, shots_with_your_xg["understat_xg"], "Understat")
    return {"yours": your_metrics, "understat": understat_metrics}
