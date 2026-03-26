"""Baseline logistic-regression xG model."""

from __future__ import annotations

BASELINE_FEATURES = ["distance_to_goal", "angle_to_goal", "is_header", "is_penalty"]

try:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError:  # pragma: no cover
    SimpleImputer = None
    LogisticRegression = None
    Pipeline = None
    StandardScaler = None


def build_baseline_model(C: float = 1.0, max_iter: int = 1000):
    """Build the calibration-anchor logistic regression pipeline."""
    _require_sklearn()
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=max_iter)),
        ]
    )


def _require_sklearn() -> None:
    if Pipeline is None or LogisticRegression is None or StandardScaler is None or SimpleImputer is None:
        raise ImportError("scikit-learn is required to build the baseline model.")
