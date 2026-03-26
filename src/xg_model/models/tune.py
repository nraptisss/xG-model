"""Optuna-driven hyperparameter tuning for the XGBoost model."""

from __future__ import annotations

from typing import Any

import numpy as np

from xg_model.models.xgb_model import build_xgb_model, infer_scale_pos_weight


def objective_factory(
    X: Any,
    y: Any,
    groups: Any | None = None,
    base_params: dict[str, Any] | None = None,
    n_splits: int = 5,
):
    """Build an Optuna objective that minimises mean cross-validated log loss."""
    try:
        from sklearn.model_selection import GroupKFold, StratifiedKFold
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-learn is required for hyperparameter tuning.") from exc

    X_values = X
    y_values = np.asarray(y)
    group_values = None if groups is None else np.asarray(groups)

    def objective(trial: Any) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
            "gamma": trial.suggest_float("gamma", 0.0, 2.0),
        }
        if base_params:
            params.update(base_params)

        if group_values is not None:
            splitter = GroupKFold(n_splits=n_splits).split(X_values, y_values, group_values)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X_values, y_values)

        losses: list[float] = []
        for train_idx, valid_idx in splitter:
            X_train, X_valid = _slice(X_values, train_idx), _slice(X_values, valid_idx)
            y_train, y_valid = y_values[train_idx], y_values[valid_idx]
            model = build_xgb_model(params, scale_pos_weight=infer_scale_pos_weight(y_train))
            model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
            preds = model.predict_proba(X_valid)[:, 1]
            losses.append(_binary_log_loss(y_valid, preds))

        return float(np.mean(losses))

    return objective


def run_optuna_search(
    X: Any,
    y: Any,
    groups: Any | None = None,
    base_params: dict[str, Any] | None = None,
    n_splits: int = 5,
    n_trials: int = 100,
):
    """Run Optuna tuning for the XGBoost model."""
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover
        raise ImportError("optuna is required for hyperparameter tuning.") from exc

    study = optuna.create_study(direction="minimize")
    study.optimize(
        objective_factory(X=X, y=y, groups=groups, base_params=base_params, n_splits=n_splits),
        n_trials=n_trials,
    )
    return study


def _slice(values: Any, indexer: np.ndarray):
    if hasattr(values, "iloc"):
        return values.iloc[indexer]
    return values[indexer]


def _binary_log_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-8, 1.0 - 1e-8)
    y_true = np.asarray(y_true, dtype=float)
    return float(-(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred)).mean())
