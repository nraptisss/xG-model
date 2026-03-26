"""SHAP explainability helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def explain_model(model: Any, X: pd.DataFrame):
    """Generate SHAP values and summary plots for a trained tree model."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError("shap is required for explainability outputs.") from exc

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    shap.force_plot(explainer.expected_value, shap_values[0], X.iloc[0], matplotlib=True, show=False)
    return shap_values
