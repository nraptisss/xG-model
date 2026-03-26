# xG Model

Implementation scaffold for the xG modelling plan in [plan.md](plan.md).

## What is included

- Source adapters for StatsBomb, Understat, FBref, and local Open Football data
- Canonical shot schema with validation helpers
- Spatial, context, and freeze-frame feature engineering
- Baseline logistic regression, XGBoost utilities, deep freeze-frame model, and ensemble logic
- Cross-validation, metrics, calibration, benchmarking, and explainability helpers
- YAML config, test coverage for core feature logic, and output/data directory layout

## Project Layout

```text
data/
  raw/
  processed/
  external/
src/
  xg_model/
    evaluation/
    features/
    ingestion/
    models/
    utils/
tests/
configs/
outputs/
  figures/
  metrics/
  models/
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Example Workflow

```python
from xg_model.features.build import build_feature_frame, get_training_columns
from xg_model.models.baseline import build_baseline_model
from xg_model.schema import coerce_shot_dataframe

shots = coerce_shot_dataframe(raw_shots_df)
features = build_feature_frame(shots)
X = features[get_training_columns("baseline")]
y = features["goal"]

model = build_baseline_model()
model.fit(X, y)
```

## Notes

- Third-party data and modelling libraries are imported lazily where possible, so the package can still be imported before every optional dependency is installed.
- The repo currently implements the production code structure and core logic from the plan; data download, tuning, and training runs still require the external packages and datasets listed in `requirements.txt`.
- Core feature engineering is covered by tests in `tests/`.
