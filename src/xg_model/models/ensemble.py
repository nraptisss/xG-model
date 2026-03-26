"""Weighted ensemble helpers for xG model outputs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable

import numpy as np


@dataclass
class EnsembleComponent:
    name: str
    model: Any
    weight: float
    requires_freeze_frame: bool = False
    predictor: Callable[[Any, Any, Any, Any], np.ndarray] | None = None


class XGEnsemble:
    """Weighted ensemble over scikit-style and deep xG models."""

    def __init__(self, components: list[EnsembleComponent]):
        self.components = components

    @classmethod
    def from_models(
        cls,
        xgb_model: Any | None = None,
        deep_model: Any | None = None,
        lr_model: Any | None = None,
        weights: tuple[float, float, float] = (0.5, 0.4, 0.1),
    ) -> "XGEnsemble":
        components: list[EnsembleComponent] = []
        if xgb_model is not None:
            components.append(EnsembleComponent(name="xgb", model=xgb_model, weight=weights[0]))
        if deep_model is not None:
            components.append(
                EnsembleComponent(
                    name="deep",
                    model=deep_model,
                    weight=weights[1],
                    requires_freeze_frame=True,
                    predictor=_predict_deep_component,
                )
            )
        if lr_model is not None:
            components.append(EnsembleComponent(name="baseline", model=lr_model, weight=weights[2]))
        return cls(components)

    def predict_proba(self, X_tabular: Any, X_freeze: Any | None = None, freeze_mask: Any | None = None) -> np.ndarray:
        """Return an ensemble probability for each shot."""
        weighted_preds: list[tuple[np.ndarray, float]] = []
        for component in self.components:
            if component.requires_freeze_frame and (X_freeze is None or freeze_mask is None):
                continue

            if component.predictor is not None:
                probs = component.predictor(component.model, X_tabular, X_freeze, freeze_mask)
            else:
                probs = _default_predict(component.model, X_tabular)
            weighted_preds.append((probs, component.weight))

        if not weighted_preds:
            raise ValueError("No ensemble components could produce predictions.")

        total_weight = sum(weight for _, weight in weighted_preds)
        return sum(pred * (weight / total_weight) for pred, weight in weighted_preds)


def optimise_weights(
    prediction_map: dict[str, np.ndarray],
    y_true: Any,
    step: float = 0.05,
) -> dict[str, Any]:
    """Grid-search simple convex ensemble weights to minimise log loss."""
    names = list(prediction_map)
    if not names:
        raise ValueError("prediction_map cannot be empty.")

    grid = np.round(np.arange(0.0, 1.0 + step, step), 10)
    best_weights: tuple[float, ...] | None = None
    best_loss = float("inf")
    y_array = np.asarray(y_true, dtype=float)

    for weights in product(grid, repeat=len(names)):
        if not np.isclose(sum(weights), 1.0):
            continue
        blended = sum(prediction_map[name] * weight for name, weight in zip(names, weights, strict=True))
        loss = _binary_log_loss(y_array, blended)
        if loss < best_loss:
            best_loss = loss
            best_weights = weights

    if best_weights is None:
        raise RuntimeError("No valid weight combination found.")

    return {
        "weights": {name: weight for name, weight in zip(names, best_weights, strict=True)},
        "log_loss": best_loss,
    }


def _default_predict(model: Any, X_tabular: Any) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_tabular)
        proba = np.asarray(proba)
        return proba[:, 1] if proba.ndim > 1 else proba.reshape(-1)
    if hasattr(model, "predict"):
        return np.asarray(model.predict(X_tabular)).reshape(-1)
    raise TypeError("Model must implement predict_proba or predict.")


def _predict_deep_component(model: Any, X_tabular: Any, X_freeze: Any, freeze_mask: Any) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_tabular, X_freeze, freeze_mask)
        proba = np.asarray(proba)
        return proba[:, 1] if proba.ndim > 1 else proba.reshape(-1)

    from xg_model.models.deep_xg import predict_deep_xg

    return predict_deep_xg(model, X_tabular, X_freeze, freeze_mask)


def _binary_log_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-8, 1.0 - 1e-8)
    y_true = np.asarray(y_true, dtype=float)
    return float(-(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred)).mean())
