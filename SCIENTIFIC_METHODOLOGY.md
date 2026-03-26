# Scientific Methodology

## Purpose

This document explains the scientific methodology used in this repository to build and evaluate an expected goals (xG) model from StatsBomb Open Data. It describes what was actually implemented and run as of March 26, 2026, why those choices were made, what the resulting evidence does and does not support, and which limitations still matter.

The goal of the project is not simply to fit a classifier that predicts whether a shot becomes a goal. The goal is to build a pre-shot probability model that is:

- scientifically interpretable
- reproducible
- resistant to obvious leakage
- meaningfully evaluated on unseen future data
- extendable to richer event and tracking-like context

## Research Question

The central research question is:

Can a pre-shot xG model that uses freeze-frame defensive context outperform a conventional location-based baseline on genuinely out-of-time football data?

This matters because many simple xG models are driven mostly by shot location and shot type, while richer event providers supply additional contextual information about defender and goalkeeper positioning. The methodological question is whether that extra information produces a stable and meaningful gain when tested on future competitions and seasons, not just on random folds from the same sample.

## Outcome Definition

The unit of analysis is a single shot.

The target variable is:

- `goal = 1` if the shot outcome is a goal
- `goal = 0` otherwise

This is a binary pre-shot modeling problem. The model estimates the probability that a shot results in a goal before the result is known.

## Data Source

The primary data source used for the strongest experiment is StatsBomb Open Data, accessed via `statsbombpy`.

This choice was made for three reasons:

1. It is public and reproducible.
2. It includes event-level shot data with structured freeze-frame information for many competitions.
3. It supports a scientifically clean workflow where another researcher can rebuild the dataset from the same public source.

The raw ingestion logic lives in [statsbomb.py](src/xg_model/ingestion/statsbomb.py), and the large modern dataset builder lives in [build_statsbomb_modern_dataset.py](scripts/build_statsbomb_modern_dataset.py).

## Dataset Construction

### Inclusion Rules

For the expanded modern experiment, I selected competition-seasons using the following filters:

- competition gender must be `male`
- competitions containing `U20` are excluded
- season end year must be `>= 2015`

These rules were chosen to create a modern senior men's sample with reasonably consistent event structure, tactical context, and data richness. The intention was to enlarge the sample substantially while avoiding junior competitions that could introduce a different shot environment.

### Final Sample

The combined processed dataset is written to `data/processed/statsbomb_modern_male_senior_2015plus_shots.parquet` when the build script is run.

The final dataset used for evaluation contains:

- `2,565` matches
- `64,703` shots
- `6,996` goals

This is a substantial increase over the initial World Cup-only prototype, which had only `1,706` shots and `183` goals. That earlier sample was enough for sanity checking, but not enough for strong scientific claims about nonlinear freeze-frame models. The expanded dataset is much more credible for that purpose.

### Caching and Resumability

The large fetch was designed to be resumable. Each competition-season is cached to its own parquet file under `data/raw/statsbomb_open/modern_male_senior`, with `.partial.parquet` checkpoints used while a season is still in progress.

This design was chosen because:

- StatsBomb Open Data fetches can be slow
- network and rate-limit interruptions are realistic
- a long-running scientific pipeline should not require a full restart after failure

The builder also uses retry and backoff around match fetches because repeated open-data requests can trigger transient HTTP failures.

## Canonical Schema and Preprocessing

All ingested shots are coerced into a canonical schema in [schema.py](src/xg_model/schema.py). The purpose of the canonical schema is to separate source-specific parsing from model-building logic.

Core canonical fields include:

- identifiers: `shot_id`, `match_id`, `source`
- context: `competition`, `season`, `team`, `player`, `minute`
- geometry: `x`, `y`
- target: `goal`
- shot metadata: `technique`, `situation`, `body_part`, `under_pressure`, `first_time`, `last_action`
- external/provider fields: `understat_xg`, `freeze_frame`
- derived freeze-frame placeholders: goalkeeper and defender context columns

This separation was chosen so that feature engineering can assume a stable input contract even when multiple data providers are supported.

### Validation

Before training, data is:

- coerced to canonical dtypes
- checked for missing required columns
- checked for duplicate `shot_id`
- checked to ensure `goal` only contains `0/1`

This validation happens in [pipeline.py](src/xg_model/pipeline.py) and [schema.py](src/xg_model/schema.py).

## Feature Engineering

Feature engineering is implemented in [build.py](src/xg_model/features/build.py), with supporting modules for spatial, context, and freeze-frame features.

The feature design was intentionally split into layers so the project could compare:

- a simple baseline with only the strongest conventional features
- a richer tabular model with context
- a freeze-frame-enhanced model

### Spatial Features

Spatial features are built in [spatial.py](src/xg_model/features/spatial.py).

Included features:

- `distance_to_goal`
- `angle_to_goal`
- `is_central`
- `distance_near_post`
- raw `x`, `y`
- `x_squared`, `y_squared`

Why these were chosen:

- distance and angle are the classic core predictors in xG literature
- centrality and near-post distance capture geometry not fully expressed by distance alone
- raw coordinates and quadratic terms let the nonlinear model learn more flexible spatial surfaces

The coordinate system uses StatsBomb's 120x80 pitch convention, with goal geometry defined in [constants.py](src/xg_model/constants.py).

### Shot Context Features

Context features are built in [context.py](src/xg_model/features/context.py).

Included features:

- `is_header`
- `is_volley`
- `is_penalty`
- `is_set_piece`
- `under_pressure`
- `is_first_touch`
- `follows_cross`
- `is_rebound`
- `minute`
- `is_second_half`
- `is_extra_time`

Why these were chosen:

- headers and volleys change shot conversion rates at similar locations
- penalties are a structurally different shot type and must be explicitly separated
- set-piece context often changes shot quality
- under-pressure and first-touch events encode some of the immediate execution difficulty
- cross and rebound context can matter independently of location
- temporal context can weakly capture fatigue, game state proxy effects, and extra-time conditions

Important current limitation:

In the current StatsBomb ingestion pipeline, `last_action` is still not reconstructed from the preceding event sequence, so `follows_cross` and `is_rebound` are effectively underused for StatsBomb data. This means the present results are slightly conservative relative to the intended context feature set.

### Freeze-Frame Features

Freeze-frame features are built in [freeze_frame.py](src/xg_model/features/freeze_frame.py).

Included features:

- `gk_dist_to_goal_line`
- `gk_lateral_offset`
- `n_defenders_in_cone`
- `dist_to_nearest_defender`
- `n_teammates_in_cone`
- `has_gk_data`

Why these were chosen:

- goalkeeper depth and lateral position directly affect open shooting lanes
- defenders in the shot cone approximate blocking pressure between shooter and goal
- nearest-defender distance approximates immediate defensive pressure
- teammates in the cone approximate crowding, rebounds, screens, and attacking support
- an explicit goalkeeper-missing flag prevents the model from confusing true geometry with missing data

These features were designed to summarize structured freeze-frame information into a compact tabular representation, rather than training a more complex spatial neural network. That was a deliberate bias toward interpretability and robustness given the available data volume.

### Penalties

Penalties are retained in the main experiments, but they are also reported separately through non-penalty metrics.

That choice was made because:

- many public xG datasets include penalties
- penalty shots are part of real match xG accounting
- penalty behavior can otherwise dominate some aggregate metrics

For that reason, the modern evaluation reports both:

- all-shot performance
- non-penalty performance

## Models Compared

### Baseline Model

The baseline model is a logistic regression pipeline in [baseline.py](src/xg_model/models/baseline.py).

Features:

- `distance_to_goal`
- `angle_to_goal`
- `is_header`
- `is_penalty`

Preprocessing:

- constant-value imputation
- feature standardization
- logistic regression

Why this baseline was chosen:

- it is simple, interpretable, and historically defensible
- it serves as a calibration anchor
- it provides a useful benchmark against which added context must justify itself

### Freeze-Frame Model

The strongest model in the current study is a gradient-boosted tree model using XGBoost, defined in [xgb_model.py](src/xg_model/models/xgb_model.py).

For the large modern holdout, the freeze model used:

- `n_estimators = 150`
- `max_depth = 3`
- `learning_rate = 0.05`
- `subsample = 0.8`
- `colsample_bytree = 0.7`

The feature set included spatial, context, and freeze-frame features.

Why this model was chosen:

- tree boosting handles nonlinear interactions well
- freeze-frame summaries likely interact in nonlinear ways
- the model is still efficient and reproducible on tabular data

### Why Class Weighting Was Not Used in the Final Probability Model

Earlier in development, I tested `scale_pos_weight` for XGBoost because goals are the minority class. That improved optimization as a classifier in some settings but damaged probability calibration, causing mean predicted xG to drift too high relative to actual goal rates.

Because xG is fundamentally a probability estimation task, not just a ranking task, I removed class weighting from the final probability-focused run. That decision improved scientific validity of the predicted probabilities.

### Ensemble

An ensemble utility exists in [ensemble.py](src/xg_model/models/ensemble.py). For the large holdout analysis, I evaluated a simple convex blend of:

- baseline predictions
- freeze-frame model predictions

The weights were tuned on a validation block by grid search over convex combinations to minimize validation log loss.

This was chosen because:

- ensembling can combine the baseline's stability with the richer model's signal
- tuning weights on a dedicated validation split avoids choosing them on the final test data

In the modern dataset, the validation-selected weights were:

- baseline `0.10`
- freeze `0.90`

This is informative: most of the useful predictive signal appears to come from the richer freeze-frame model once enough data is available.

## Train, Validation, and Test Design

The strongest experiment is an out-of-time split defined in [evaluate_statsbomb_modern_holdout.py](scripts/evaluate_statsbomb_modern_holdout.py).

Split definition:

- training: seasons ending in `2019` or earlier
- validation: `2020` and `2021`
- test: `2022` and later

Counts:

- training: `51,266` shots, `5,398` goals
- validation: `2,880` shots, `367` goals
- test: `10,557` shots, `1,231` goals across `412` matches

Why a temporal split was chosen:

- random row-wise splits can overstate performance when the future distribution matters
- football event data is not identically distributed across competitions and seasons
- a future holdout is much closer to the real deployment question

This was a deliberate scientific choice to prefer realism over the slightly lower variance of random cross-validation.

## Metrics

Model evaluation is implemented in [metrics.py](src/xg_model/evaluation/metrics.py).

The primary metrics were:

- log loss
- Brier score
- AUC ROC
- expected calibration error (ECE)
- mean predicted xG vs actual goal rate

Why these metrics were chosen:

- log loss is the main proper scoring rule for probabilistic classification
- Brier score gives a squared-error view of probability quality
- AUC measures ranking ability
- ECE checks calibration quality
- mean predicted xG compared with actual goal rate is a useful aggregate sanity check

Log loss was treated as the primary optimization metric because it directly rewards well-calibrated probability estimates and strongly penalizes overconfident mistakes.

## Uncertainty Quantification

To avoid overinterpreting a single point estimate, I added a match-level bootstrap in [evaluate_statsbomb_modern_holdout.py](scripts/evaluate_statsbomb_modern_holdout.py).

Procedure:

- resample matches with replacement
- include all shots from each sampled match
- recompute differences between baseline and ensemble on each bootstrap sample
- report mean difference and 95% interval

Why match-level bootstrap instead of shot-level bootstrap:

- shots within a match are not independent
- match-level resampling better respects within-match correlation structure

For the modern holdout, the bootstrap showed a positive average improvement over baseline:

- log-loss improvement mean: `0.0193`
- 95% interval: `[0.0156, 0.0228]`
- Brier improvement mean: `0.00538`
- 95% interval: `[0.00422, 0.00659]`

This supports the conclusion that the observed gain is unlikely to be just random noise in the test sample.

## Results

The latest large out-of-time evaluation is stored at [statsbomb_modern_male_senior_holdout.json](outputs/metrics/statsbomb_modern_male_senior_holdout.json), with the accompanying calibration plot at [statsbomb_modern_male_senior_holdout_calibration.png](outputs/figures/statsbomb_modern_male_senior_holdout_calibration.png).

### All Shots

Baseline:

- log loss: `0.2933`
- Brier score: `0.0835`
- AUC: `0.7870`
- ECE: `0.0087`

Freeze model:

- log loss: `0.2738`
- Brier score: `0.0781`
- AUC: `0.8187`
- ECE: `0.0077`

Validation-tuned ensemble:

- log loss: `0.2740`
- Brier score: `0.0781`
- AUC: `0.8180`
- ECE: `0.0082`

### Non-Penalty Shots

Baseline:

- log loss: `0.2844`
- Brier score: `0.0800`
- AUC: `0.7493`
- ECE: `0.0081`

Freeze model:

- log loss: `0.2681`
- Brier score: `0.0761`
- AUC: `0.7865`
- ECE: `0.0065`

Validation-tuned ensemble:

- log loss: `0.2681`
- Brier score: `0.0761`
- AUC: `0.7859`
- ECE: `0.0067`

## Interpretation of the Results

The main scientific conclusion is:

Given a sufficiently large modern StatsBomb sample and a genuinely out-of-time holdout, freeze-frame information adds real predictive value over a conventional location-based baseline.

A few details matter:

- The freeze-frame model clearly outperforms the baseline.
- The ensemble is competitive, but on the large holdout it is not materially better than the freeze model by itself.
- Once the sample size became large enough, the richer model no longer needed the baseline to carry most of the signal.
- Calibration remained good, not just ranking performance, which is important for xG use cases.

This is much stronger evidence than the earlier World Cup-only prototype because:

- the training data is much larger
- the test set is larger
- the test set is future data
- model choices were validated on a dedicated validation block rather than chosen directly from the test tournament

## Scientific Choices That Improved Validity

Several choices were made specifically to improve scientific credibility rather than just maximize a score:

1. Use only pre-shot information. No post-shot outcome information or shot-placement variables were included.
2. Evaluate on future seasons rather than a random split.
3. Keep a simple baseline for comparison instead of reporting only the strongest model.
4. Report calibration metrics, not only discrimination metrics.
5. Report non-penalty metrics separately.
6. Use match-level bootstrap intervals to quantify uncertainty.
7. Keep the feature representation interpretable enough to reason about failure modes.

## Remaining Limitations

Even with the larger sample, the study still has important limitations.

### Provider Dependence

The main strong experiment is built entirely on StatsBomb Open Data. That means the current claims are strongest for this provider's event definitions, coordinate conventions, and freeze-frame availability. The results are scientifically meaningful, but they are not yet a cross-provider benchmark.

### Incomplete Last-Action Reconstruction

As noted earlier, `last_action` is not yet reconstructed in the StatsBomb ingestion layer. That means `follows_cross` and `is_rebound` are currently understated in the StatsBomb runs. This does not create leakage or invalidate the model, but it means the feature set is not yet at its intended completeness.

### Feature Representation Still Simplifies Freeze Frames

The current freeze-frame model compresses the full player arrangement into a small set of summary statistics. That is a practical and interpretable choice, but it necessarily loses some spatial structure. A more advanced model could treat freeze frames more directly, but that would require more data and much stronger regularization discipline.

### No External Calibration Layer Yet

The current evaluation reports raw model probabilities. There is support for isotonic calibration in [metrics.py](src/xg_model/evaluation/metrics.py), but a dedicated calibration stage has not yet been added to the main modern evaluation workflow.

### Competition Selection

The dataset uses modern senior men's open-data competitions from 2015 onward. That is scientifically reasonable, but it is still a selection choice. Any claim should be framed as applying to this sample frame, not automatically to every league or era.

## What Can Be Claimed Responsibly

The current evidence supports the following responsible claim:

Within modern senior men's StatsBomb Open Data from 2015 onward, a freeze-frame-enhanced pre-shot xG model substantially outperforms a conventional baseline on a future holdout, with good calibration and stable gains on both all-shot and non-penalty evaluation.

The current evidence does not yet justify the stronger claim that this is a universally best or production-final xG model across providers, competitions, and deployment settings.

## Reproducibility

To reproduce the large-data study:

1. Build the dataset:

```powershell
python scripts\build_statsbomb_modern_dataset.py
```

2. Run the temporal holdout evaluation:

```powershell
python scripts\evaluate_statsbomb_modern_holdout.py
```

Key outputs:

- processed dataset: `data/processed/statsbomb_modern_male_senior_2015plus_shots.parquet`
- dataset manifest: `data/processed/statsbomb_modern_male_senior_2015plus_manifest.json`
- holdout metrics: [statsbomb_modern_male_senior_holdout.json](outputs/metrics/statsbomb_modern_male_senior_holdout.json)
- calibration figure: [statsbomb_modern_male_senior_holdout_calibration.png](outputs/figures/statsbomb_modern_male_senior_holdout_calibration.png)

## Next Scientific Steps

The most valuable next steps would be:

1. Reconstruct `last_action` from the event sequence so cross and rebound context are truly available.
2. Add an explicit calibration stage fitted only on a dedicated calibration block.
3. Validate on an external provider or untouched competition family.
4. Compare against a stronger penalized logistic or GAM baseline, not only the minimal baseline.
5. Add uncertainty analysis across competition families, not only the aggregate test set.

## Bottom Line

The project began with a scientifically useful but small prototype. It now has a much stronger empirical foundation.

The most important methodological choices were:

- use public reproducible data
- build a canonical schema
- restrict features to pre-shot information
- compare a simple baseline with a richer freeze-frame model
- split by time rather than randomly
- report proper scoring rules and calibration
- quantify uncertainty at the match level

Those choices were made to prioritize meaningful evidence over flattering but fragile scores. On the current large holdout, that design choice paid off: the richer freeze-frame model shows a real and stable improvement.
