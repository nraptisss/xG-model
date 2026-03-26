"""XGBoost model helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 10,
    "gamma": 1.0,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": 42,
}

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def infer_scale_pos_weight(y: Any) -> float:
    """Estimate an xgboost scale_pos_weight from a binary target."""
    values = np.asarray(y)
    n_pos = int((values == 1).sum())
    n_neg = int((values == 0).sum())
    return float(n_neg / max(n_pos, 1))


def build_xgb_model(overrides: dict[str, Any] | None = None, scale_pos_weight: float | None = None):
    """Build an XGBoost classifier with plan defaults."""
    if XGBClassifier is None:
        raise ImportError("xgboost is required to build the XGBoost model.")

    params = DEFAULT_XGB_PARAMS.copy()
    if overrides:
        params.update(overrides)
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return XGBClassifier(**params)


def fit_xgb_model(
    X_train: Any,
    y_train: Any,
    X_valid: Any | None = None,
    y_valid: Any | None = None,
    overrides: dict[str, Any] | None = None,
):
    """Fit an XGBoost model with an automatically inferred class weight."""
    model = build_xgb_model(overrides=overrides, scale_pos_weight=infer_scale_pos_weight(y_train))
    fit_kwargs: dict[str, Any] = {}
    if X_valid is not None and y_valid is not None:
        fit_kwargs["eval_set"] = [(X_valid, y_valid)]
        fit_kwargs["verbose"] = False
    model.fit(X_train, y_train, **fit_kwargs)
    return model
