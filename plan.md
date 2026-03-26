# xG Model Master Plan
### Build the best expected goals model using only public data

---

## Mission

Build a production-grade xG model that outperforms commercial models (Opta, StatsBomb, Transfermarkt) on calibration, log-loss, and predictive validity. Use only freely available data. Ship clean, modular Python code throughout.

---

## Project Structure

```
xg_model/
├── data/
│   ├── raw/                    # Never modified after download
│   ├── processed/              # Cleaned, merged, feature-engineered
│   └── external/               # Pitch geometry, league mappings, etc.
├── src/
│   ├── ingestion/              # One file per data source
│   ├── features/               # Feature engineering modules
│   ├── models/                 # Model definitions and training
│   ├── evaluation/             # Metrics, calibration, diagnostics
│   └── utils/                  # Shared helpers
├── notebooks/                  # Exploration only, no production logic here
├── tests/
├── configs/                    # YAML configs for experiments
├── outputs/
│   ├── models/                 # Serialized models
│   ├── metrics/                # Evaluation artefacts
│   └── figures/                # Plots
├── requirements.txt
└── README.md
```

---

## Phase 1 — Data Acquisition

### 1.1 StatsBomb Open Data (Primary)
**Why:** Only public dataset with freeze frames (player positions at moment of shot).
This is the single biggest alpha over simple distance/angle models.

```bash
pip install statsbombpy
```

```python
# src/ingestion/statsbomb.py
from statsbombpy import sb
import pandas as pd

def get_all_shots() -> pd.DataFrame:
    """Pull every shot from every available StatsBomb match."""
    comps = sb.competitions()
    all_shots = []

    for _, comp in comps.iterrows():
        matches = sb.matches(
            competition_id=comp.competition_id,
            season_id=comp.season_id
        )
        for match_id in matches.match_id:
            events = sb.events(match_id=match_id)
            shots = events[events.type == "Shot"].copy()
            shots["match_id"] = match_id
            shots["competition"] = comp.competition_name
            shots["season"] = comp.season_name
            all_shots.append(shots)

    return pd.concat(all_shots, ignore_index=True)

def get_freeze_frames(match_id: int) -> pd.DataFrame:
    """Pull freeze frames for a specific match."""
    return sb.frames(match_id=match_id)
```

**Available data (~3,000 matches):**
- La Liga (multiple seasons)
- Women's World Cup, Euro
- Champions League
- NWSL, FA WSL
- FIFA World Cup 2018, 2022

---

### 1.2 Understat (Volume — ~300k shots)
**Why:** Much larger dataset. No freeze frames, but has player and match context.

```bash
pip install understat
```

```python
# src/ingestion/understat.py
import asyncio
from understat import Understat
import aiohttp

async def get_league_shots(league: str, season: int) -> list[dict]:
    async with aiohttp.ClientSession() as session:
        understat = Understat(session)
        matches = await understat.get_league_results(league, season)
        all_shots = []
        for match in matches:
            shots = await understat.get_match_shots(match["id"])
            all_shots.extend(shots["h"] + shots["a"])
        return all_shots

# Leagues: "EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1", "RFPL"
# Seasons: 2014-2024
```

**Understat features available:** x, y, situation (open play / corner / free kick / set piece),
shot type (head / foot), last_action (pass / cross / rebound etc.), player, minute

---

### 1.3 FBref via soccerdata (Supplementary context)
**Why:** Team-level and player-level aggregated data. Useful for pre-match features
and for validating your model's xG totals against published figures.

```bash
pip install soccerdata
```

```python
# src/ingestion/fbref.py
import soccerdata as sd

def get_team_shooting(league: str, season: str) -> pd.DataFrame:
    fbref = sd.FBref(leagues=league, seasons=season)
    return fbref.read_team_season_stats("shooting")
```

---

### 1.4 Open Football (Historical match results)
**Why:** Needed to validate that predicted xG correlates with actual results at scale.

```bash
# Clone: https://github.com/openfootball/football.json
# Covers 40+ leagues, 2000-present, MIT licensed
```

---

### Data Merge Strategy

StatsBomb is the gold standard. Train the freeze-frame-powered model on StatsBomb,
then train a separate "lite" model on Understat's larger corpus. Ensemble them where
freeze frame data is unavailable.

```python
# Canonical shot schema — all sources must conform to this
SHOT_SCHEMA = {
    "shot_id": str,
    "match_id": str,
    "source": str,              # "statsbomb" | "understat"
    "x": float,                 # 0-120 (StatsBomb pitch coords)
    "y": float,                 # 0-80
    "goal": int,                # 0 or 1
    "technique": str,           # "head" | "foot" | "volley" | "backheel"
    "situation": str,           # "open_play" | "corner" | "free_kick" | "penalty"
    "body_part": str,
    "under_pressure": bool,
    "minute": int,
    "competition": str,
    "season": str,
    # Freeze frame features (StatsBomb only - NaN for Understat)
    "gk_dist_to_goal_line": float,
    "gk_lateral_offset": float,
    "n_defenders_in_cone": int,
    "dist_to_nearest_defender": float,
    "n_teammates_in_cone": int,
}
```

---

## Phase 2 — Feature Engineering

This is where you win. Every feature below has literature support or empirical basis.

### 2.1 Core Spatial Features

```python
# src/features/spatial.py
import numpy as np

GOAL_X = 120.0
GOAL_Y = 40.0
GOAL_WIDTH = 7.32   # metres, scaled to pitch coords
POST_LEFT_Y = GOAL_Y - (GOAL_WIDTH / 2)
POST_RIGHT_Y = GOAL_Y + (GOAL_WIDTH / 2)

def distance_to_goal(x: float, y: float) -> float:
    return np.sqrt((GOAL_X - x)**2 + (GOAL_Y - y)**2)

def angle_to_goal(x: float, y: float) -> float:
    """Angle subtended by the goal posts from shot location (degrees)."""
    dx = GOAL_X - x
    dy_left = POST_LEFT_Y - y
    dy_right = POST_RIGHT_Y - y
    angle_left = np.arctan2(dy_left, dx)
    angle_right = np.arctan2(dy_right, dx)
    angle = np.abs(angle_left - angle_right)
    return np.degrees(angle)

def is_central(y: float, threshold: float = 10.0) -> bool:
    """Is the shot within the central channel?"""
    return abs(y - GOAL_Y) < threshold

def distance_to_near_post(x: float, y: float) -> float:
    near_post_y = POST_LEFT_Y if y < GOAL_Y else POST_RIGHT_Y
    return np.sqrt((GOAL_X - x)**2 + (near_post_y - y)**2)
```

### 2.2 Freeze Frame Features (StatsBomb only — your biggest edge)

```python
# src/features/freeze_frame.py

def extract_freeze_frame_features(freeze_frame: list[dict], shot_x: float, shot_y: float) -> dict:
    """
    freeze_frame: list of dicts with keys:
        location: [x, y]
        teammate: bool
        position: {name: str}
        actor: bool   # the shooter
    """
    defenders = [p for p in freeze_frame if not p["teammate"] and not p["actor"]]
    teammates = [p for p in freeze_frame if p["teammate"] and not p["actor"]]
    gk = next((p for p in defenders if p.get("position", {}).get("name") == "Goalkeeper"), None)

    gk_dist_to_goal_line = GOAL_X - gk["location"][0] if gk else np.nan
    gk_lateral_offset = abs(gk["location"][1] - GOAL_Y) if gk else np.nan

    cone_defenders = count_players_in_cone(defenders, shot_x, shot_y)
    cone_teammates = count_players_in_cone(teammates, shot_x, shot_y)

    if defenders:
        dists = [np.sqrt((p["location"][0] - shot_x)**2 + (p["location"][1] - shot_y)**2) for p in defenders]
        nearest_def_dist = min(dists)
    else:
        nearest_def_dist = np.nan

    return {
        "gk_dist_to_goal_line": gk_dist_to_goal_line,
        "gk_lateral_offset": gk_lateral_offset,
        "n_defenders_in_cone": cone_defenders,
        "n_teammates_in_cone": cone_teammates,
        "dist_to_nearest_defender": nearest_def_dist,
        "has_gk_data": gk is not None,
    }

def count_players_in_cone(players: list, shot_x: float, shot_y: float) -> int:
    """Count players inside the triangle from shooter to both posts."""
    return sum(1 for p in players if is_in_shot_cone(p["location"][0], p["location"][1], shot_x, shot_y))

def is_in_shot_cone(px: float, py: float, sx: float, sy: float) -> bool:
    """Check if point (px, py) lies in the triangle: shooter -> left post -> right post."""
    def sign(p1, p2, p3):
        return (p1[0]-p3[0])*(p2[1]-p3[1]) - (p2[0]-p3[0])*(p1[1]-p3[1])

    t = (sx, sy)
    v1 = (GOAL_X, POST_LEFT_Y)
    v2 = (GOAL_X, POST_RIGHT_Y)
    p = (px, py)

    d1, d2, d3 = sign(p, t, v1), sign(p, t, v2), sign(v1, t, v2)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)
```

### 2.3 Shot Context Features

```python
# src/features/context.py

def encode_shot_context(shot: dict) -> dict:
    return {
        "is_header": shot.get("body_part", "") in ["Head"],
        "is_volley": "volley" in shot.get("shot_technique", "").lower(),
        "is_penalty": shot.get("shot_type", "") == "Penalty",
        "is_set_piece": shot.get("shot_type", "") in ["Free Kick", "Corner"],
        "under_pressure": bool(shot.get("under_pressure")),
        "is_first_touch": shot.get("first_time", False),
        "follows_cross": shot.get("last_action", "") in ["Cross", "Head Pass"],
        "is_rebound": shot.get("last_action") == "Save",
        "minute": shot.get("minute", 45),
        "is_second_half": shot.get("minute", 0) >= 45,
        "is_extra_time": shot.get("minute", 0) >= 90,
    }
```

### 2.4 Full Feature Matrix

| Feature | Type | Source |
|---|---|---|
| distance_to_goal | continuous | All |
| angle_to_goal | continuous | All |
| is_central | binary | All |
| distance_near_post | continuous | All |
| x, y (raw) | continuous | All |
| x_squared, y_squared | continuous | All |
| is_header | binary | All |
| is_penalty | binary | All |
| is_set_piece | binary | All |
| under_pressure | binary | StatsBomb |
| is_first_touch | binary | StatsBomb |
| follows_cross | binary | All |
| is_rebound | binary | All |
| minute | continuous | All |
| gk_dist_to_goal_line | continuous | StatsBomb |
| gk_lateral_offset | continuous | StatsBomb |
| n_defenders_in_cone | integer | StatsBomb |
| dist_to_nearest_defender | continuous | StatsBomb |
| n_teammates_in_cone | integer | StatsBomb |

---

## Phase 3 — Modelling

### 3.1 Baseline: Logistic Regression

Train this first. It sets the calibration benchmark.
Any model that doesn't beat it substantially is not worth shipping.

```python
# src/models/baseline.py
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

BASELINE_FEATURES = ["distance_to_goal", "angle_to_goal", "is_header", "is_penalty"]

baseline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(C=1.0, max_iter=1000))
])
```

### 3.2 Main Model: XGBoost

```python
# src/models/xgb_model.py
from xgboost import XGBClassifier

xgb_params = {
    "n_estimators": 500,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 10,     # Prevent overfitting on rare shots
    "gamma": 1.0,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "eval_metric": "logloss",
    "use_label_encoder": False,
    "tree_method": "hist",
    "random_state": 42,
}
```

### 3.3 Deep Model: Neural Network with Freeze Frame Encoder

For the full StatsBomb model only. Encodes spatial layout of players via a small
position encoder, then concatenates with tabular shot features.

```python
# src/models/deep_xg.py
import torch
import torch.nn as nn

class FreezeFrameEncoder(nn.Module):
    """Encode a variable-length set of player positions as a fixed-size vector."""
    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(3, hidden_dim),   # [x, y, is_teammate]
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, player_positions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # player_positions: [B, N, 3]  mask: [B, N]
        emb = self.embed(player_positions)      # [B, N, H]
        emb = emb * mask.unsqueeze(-1)          # zero out padding
        return emb.sum(dim=1)                   # sum pooling

class DeepXG(nn.Module):
    def __init__(self, tabular_dim: int, freeze_dim: int = 32):
        super().__init__()
        self.freeze_encoder = FreezeFrameEncoder(freeze_dim)
        self.head = nn.Sequential(
            nn.Linear(tabular_dim + freeze_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, tabular: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor):
        ff_emb = self.freeze_encoder(positions, mask)
        x = torch.cat([tabular, ff_emb], dim=-1)
        return self.head(x).squeeze(-1)
```

### 3.4 Final Ensemble

```python
# src/models/ensemble.py
import numpy as np

class xGEnsemble:
    """
    Weighted ensemble of:
    - XGBoost (tabular features only)  — available for all shots
    - Deep xG (freeze frame)           — available for StatsBomb shots only
    - Logistic Regression              — calibration anchor
    """
    def __init__(self, xgb_model, deep_model, lr_model, weights=(0.5, 0.4, 0.1)):
        self.models = [xgb_model, deep_model, lr_model]
        self.weights = weights

    def predict_proba(self, X_tabular, X_freeze=None) -> np.ndarray:
        preds = []
        for i, model in enumerate(self.models):
            if i == 1 and X_freeze is None:
                continue
            p = model.predict_proba(X_tabular)[:, 1]
            preds.append((p, self.weights[i]))

        total_w = sum(w for _, w in preds)
        return sum(p * w / total_w for p, w in preds)
```

---

## Phase 4 — Training Protocol

### 4.1 Cross-Validation Strategy

**Do NOT do random splits.** Shots within a match are correlated.
You must split by match or by season.

```python
# src/evaluation/cv.py
from sklearn.model_selection import GroupKFold

def get_cv_splits(shots: pd.DataFrame, n_splits: int = 5):
    """Group by match_id — no data leakage across matches."""
    gkf = GroupKFold(n_splits=n_splits)
    groups = shots["match_id"]
    return gkf.split(shots, shots["goal"], groups)
```

For final evaluation: train on Seasons 2015-2022, test on 2023-2024.
Never use future seasons to tune hyperparameters.

### 4.2 Handling Class Imbalance

Goals are ~10% of shots. Do NOT oversample — it will destroy calibration.
Instead, rely on scale_pos_weight in XGBoost and use calibration post-hoc.

```python
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos   # ~9 for most datasets

xgb_params["scale_pos_weight"] = scale_pos_weight
```

### 4.3 Hyperparameter Search

```python
# src/models/tune.py
import optuna

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
        "gamma": trial.suggest_float("gamma", 0, 2),
    }
    # CV with GroupKFold — return mean log loss across folds
    ...

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)
```

---

## Phase 5 — Evaluation

### 5.1 Core Metrics

```python
# src/evaluation/metrics.py
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from sklearn.calibration import calibration_curve

def evaluate_xg_model(y_true, y_pred_proba, model_name="Model"):
    return {
        "log_loss": log_loss(y_true, y_pred_proba),
        "brier_score": brier_score_loss(y_true, y_pred_proba),
        "auc_roc": roc_auc_score(y_true, y_pred_proba),
        "mean_xg": y_pred_proba.mean(),
        "actual_goal_rate": y_true.mean(),
    }
```

### 5.2 Calibration Curve (The Most Important Plot)

```python
def plot_calibration(y_true, preds_dict: dict, n_bins: int = 10):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for name, y_pred in preds_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, y_pred, n_bins=n_bins)
        ax.plot(mean_pred, frac_pos, "s-", label=name)

    ax.set_xlabel("Mean predicted xG")
    ax.set_ylabel("Actual goal rate")
    ax.legend()
    ax.set_title("Calibration Curve")
    plt.tight_layout()
    return fig
```

### 5.3 Seasonal Validation (The Real Test)

A well-calibrated xG model's season totals should predict actual goals.
Run this for every team across held-out seasons. Pearson r should be > 0.85.

```python
def validate_season_totals(shots: pd.DataFrame, xg_col: str, goal_col: str) -> pd.DataFrame:
    summary = shots.groupby(["season", "team"]).agg(
        xg_sum=(xg_col, "sum"),
        goals=(goal_col, "sum"),
        n_shots=("goal", "count")
    ).reset_index()

    r = summary["xg_sum"].corr(summary["goals"])
    print(f"xG vs Goals Pearson r: {r:.4f}")
    return summary
```

### 5.4 Calibration Post-Processing

If your calibration curve is not tight, apply isotonic regression as a final step.
Fit it on a held-out calibration set, not training data.

```python
from sklearn.isotonic import IsotonicRegression

ir = IsotonicRegression(out_of_bounds="clip")
ir.fit(y_pred_calib_proba, y_calib)
y_pred_calibrated = ir.predict(y_pred_test_proba)
```

---

## Phase 6 — Benchmarking Against Known Models

Use Understat's published xG values as a benchmark on held-out shots.

```python
# src/evaluation/benchmark.py

def compare_against_understat(shots_with_your_xg: pd.DataFrame) -> dict:
    """
    shots_with_your_xg must have columns:
    - your_xg, understat_xg, goal
    """
    y_true = shots_with_your_xg["goal"]
    your_metrics = evaluate_xg_model(y_true, shots_with_your_xg["your_xg"], "Your Model")
    their_metrics = evaluate_xg_model(y_true, shots_with_your_xg["understat_xg"], "Understat")

    print("Your Model vs Understat:")
    for k in your_metrics:
        print(f"  {k}: {your_metrics[k]:.4f} vs {their_metrics[k]:.4f}")

    return {"yours": your_metrics, "understat": their_metrics}
```

---

## Phase 7 — Explainability

```python
# src/evaluation/explain.py
import shap

def explain_model(model, X: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Global feature importance
    shap.summary_plot(shap_values, X, plot_type="bar")

    # Single shot explanation
    shap.force_plot(explainer.expected_value, shap_values[0], X.iloc[0])

    return shap_values
```

---

## Phase 8 — Stretch Goals

Once the base model is solid, these are the highest-ROI improvements:

**Post-Shot xG:** Train a second model using shot placement data (StatsBomb
shot.end_location) to produce probability conditioned on where the ball went,
not just where it was struck from. Much higher signal.

**xGoT (Expected Goals on Target):** Separate model that asks: given the shot
is on target, what is the save probability? Features: placement x/y on goal face,
GK position, shot technique.

**Time-Decay / Game-State Model:** Does shot quality change with score? Model xG
as a function of score, minute, and home/away using GAM or mixed effects.

**Chain xG:** Credit entire possession chains, not just shots. Implement with
event sequences and a Transformer or LSTM over possession events.

---

## Execution Checklist

- [ ] Phase 1: Ingest StatsBomb open data, save to data/raw/statsbomb/
- [ ] Phase 1: Ingest Understat for EPL, La Liga, Bundesliga 2015-2024
- [ ] Phase 2: Build and unit-test all feature functions
- [ ] Phase 2: Merge all sources into canonical schema, save as data/processed/shots.parquet
- [ ] Phase 3: Train logistic regression baseline, record Brier + log-loss
- [ ] Phase 3: Train XGBoost with GroupKFold CV, tune with Optuna (100 trials)
- [ ] Phase 3: Train Deep xG on StatsBomb freeze frame subset
- [ ] Phase 4: Ensemble the three models, find optimal weights on validation set
- [ ] Phase 5: Plot calibration curve (should hug the diagonal)
- [ ] Phase 5: Validate season totals — Pearson r target > 0.85
- [ ] Phase 6: Benchmark against Understat published xG, beat their Brier score
- [ ] Phase 7: SHAP explainability for top 20 features
- [ ] Phase 8 (optional): Post-shot xG extension

---

## Key Dependencies

```
statsbombpy>=1.0.0
understat>=0.1
soccerdata>=0.1.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=1.7.0
lightgbm>=4.0.0
torch>=2.0.0
optuna>=3.0.0
shap>=0.42.0
matplotlib>=3.7.0
seaborn>=0.12.0
pyarrow>=12.0.0
aiohttp>=3.8.0
pytest>=7.0.0
```

---

## Guiding Principles

1. **Calibration > Discrimination.** A model with AUC 0.83 and perfect calibration
   beats one with AUC 0.86 and a biased curve.
2. **Never leak future data.** Always split by match, not by row.
3. **Freeze frames are your moat.** They are what no simple public model has.
4. **Validate at the season level.** Shot-level metrics can look fine while season
   totals are off — always check both.
5. **Ship a lite model too.** The freeze-frame model is powerful but requires
   StatsBomb data. Maintain a parallel tabular-only model for broader coverage.