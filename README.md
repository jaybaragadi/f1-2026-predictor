# F1 Race Predictor

An AI-powered Formula 1 race prediction system that uses a 5-algorithm stacking ensemble trained on leak-free historical data to predict Grand Prix finishing positions. The pipeline is season-agnostic: it targets `Config.SEASON` (currently 2026) and moves to 2027+ by adding reference CSVs — no code changes.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey?style=for-the-badge&logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-green?style=for-the-badge)

---

## Features

- **Season-agnostic** — season comes from `TARGET_SEASON` or the latest complete set of `data/reference/{season}_{drivers,teams,calendar}.csv`; `python season_data.py rollover --season 2027` creates the next season's files
- **Leak-free ML model** — driver features use `.shift(1)`, team/circuit features only aggregate *previous races* (no teammate same-race leakage), imputation is fitted on the training split only, and all CV is forward-chaining (`TimeSeriesSplit` over races)
- **Explicit DNF handling** — non-finishers get `Position = last classified + 1` and `IsDNF = 1`, identically in collection and training
- **Unique finishing order** — predictions are ranked 1..N with deterministic tie-breaking (grid, then driver number)
- **5-algorithm stacking ensemble** — Ridge, Lasso, XGBoost, GradientBoosting, RandomForest with Ridge meta-learner
- **50 engineered features** including rolling form, track-specific performance, qualifying form, teammate gaps, championship pressure, reliability, and career stats
- **Dynamic feature cache** — app.py adapts automatically to any feature set; no hardcoded lists
- **Track-aware predictions** — circuit history for each driver and team is looked up per-race
- **Auto-retrain pipeline** — after each race, `auto_retrain.py --round N` (or `--all`) fetches FastF1 data, appends to the dataset, rebuilds features, and retrains
- **GitHub Actions** — CI (pytest + smoke train + `/api/predict`) on every PR; scheduled retrain Mon/Tue 06:00 UTC that fails loudly and commits updated artifacts

---

## Model Performance

| Metric | Training | Test (most recent 20% of races) |
|--------|----------|------|
| Accuracy within ±2 positions | 55.1% | **39.6%** |
| MAE | 2.33 positions | 3.24 positions |
| R² | 0.701 | 0.443 |
| Forward-chaining CV R² (train split) | 0.508 ± 0.092 | |

> **Why ~40% and not 80%+?**
> Earlier versions reported 82% accuracy, but that was inflated by data leakage — rolling features included the current race's result when predicting that same race, and `train_test_split()` randomly mixed future races into training. After fixing both issues with `.shift(1)` throughout and switching to a time-based split, the honest test accuracy is ~40% within ±2 positions. Later fixes removed the remaining leaks (team/circuit aggregates that included teammates' same-race results, whole-dataset median imputation, KFold CV inside stacking and tuning). This is genuine generalisation on unseen future races, which is the only number that matters for real-world use.

### Top Features (by XGBoost importance)

| Feature | Importance | Description |
|---------|-----------|-------------|
| Points_Rolling_10 | 33.4% | 10-race points average (prior races only) |
| Points_Rolling_5 | 11.7% | 5-race points form |
| ChampionshipPosition | 10.0% | Standings position before the race |
| Position_Rolling_10 | 6.1% | 10-race finishing average |
| TeamRaceAvgPosition | 5.7% | Team's average finish over previous races |
| GridPosition | 4.2% | Qualifying result for this race |

---------|-----------|-------------|
| Points_Rolling_10 | 34.1% | 10-race points average (prior races only) |
| ChampionshipPosition | 11.2% | Current standings position |
| TeamYearBest | 9.7% | Best result for driver's team this year |
| Points_Rolling_5 | 6.4% | 5-race points form |
| GridPosition | 3.6% | Qualifying result for this race |
| GridPosition_Rolling_5 | 1.5% | Recent qualifying trend |
| Track features (7 total) | 4.0% | Circuit-specific history |

---

## Quick Start

### Prerequisites

- Python 3.11+
- 4 GB RAM (for model training with hyperparameter tuning)
- Internet connection (for FastF1 caching on first run)

### 1. Clone and install

```bash
git clone https://github.com/jaybaragadi/f1-2026-predictor.git
cd f1-2026-predictor

python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Build features

```bash
# Windows (PowerShell / Git Bash)
PYTHONIOENCODING=utf-8 python feature_engineering/build_features.py

# macOS / Linux
python feature_engineering/build_features.py
```

Expected output:
```
Output samples: 1395
Output features: 62
All rolling/expanding features are leak-free (shift(1) applied)
Features saved to: data/processed/f1_race_features.csv
```

### 3. Train the model

```bash
PYTHONIOENCODING=utf-8 python model/train_model.py
```

Expected output:
```
Features: 50
Train/test split: 80% / 20% (TIME-BASED)
Test accuracy (±2): 40.9%
Test R²: 0.451
Model saved to: model/saved_models/
```

> Training takes several minutes with hyperparameter tuning (temporal CV). Set `F1_TUNE_HYPERPARAMETERS=0` to skip tuning, or `F1_FAST_TRAIN=1` for a ~10-second smoke run.

### 4. Run the app

```bash
PYTHONIOENCODING=utf-8 python app/app.py
```

Open: **http://127.0.0.1:5001**

---

## How to Use

1. **Select a race** from the season calendar dropdown
2. **Enter grid positions** — manually type qualifying results, or click **Load Default Grid** for a championship-order baseline
3. **Click Predict** — results appear instantly with predicted finishing order, grid position, and positions gained/lost
4. **Compare circuits** — run the same grid through Monaco vs Monza to see how track history shapes predictions

---

## Project Structure

```
f1-2026-predictor/
├── app/
│   ├── app.py                        # Flask backend, F1RacePredictor class
│   ├── templates/
│   │   └── index.html                # Single-page UI
│   └── static/
│       ├── css/style.css             # F1-themed dark UI
│       └── js/main.js                # API calls, grid validation, toast notifications
│
├── feature_engineering/
│   └── build_features.py             # 50-feature leak-free pipeline
│
├── model/
│   ├── train_model.py                # 5-algorithm stacking ensemble
│   └── saved_models/
│       ├── f1_race_predictor_model.pkl   # Pipeline: SimpleImputer -> StandardScaler -> ensemble
│       ├── feature_columns.pkl
│       └── model_metadata.json       # accuracy, R², feature importance
│
├── data/
│   ├── raw/
│   │   ├── historical_race_results.csv   # 1,395 rows (2023–2025)
│   │   ├── historical_quali_results.csv
│   │   └── historical_standings.csv
│   ├── processed/
│   │   └── f1_race_features.csv          # output of build_features.py
│   └── reference/
│       ├── {season}_drivers.csv          # numbers, codes, teams, champion flag
│       ├── {season}_teams.csv            # teams, power units, historical names
│       └── {season}_calendar.csv         # rounds, dates, sprint format, CircuitKey
│
├── auto_retrain.py                   # Post-race retrain pipeline
├── grid_manager.py                   # Default grid logic
├── config.py                         # Paths, Config.SEASON resolution, CORS, training flags
├── season_data.py                    # Reference loaders + season rollover CLI
├── tests/                            # pytest suite
├── requirements.txt
└── .github/
    └── workflows/
        ├── ci.yml                    # pytest + smoke train/predict + rollover dry run
        └── auto-retrain.yml          # post-race-weekend retrain
```

---

## Feature Engineering

All 50 model features are computed in `feature_engineering/build_features.py` with strict leak-prevention:

| Group | Features | Leak-prevention |
|-------|----------|-----------------|
| Rolling form (3/5/10 race) | Position, Points, PositionsGained, Podiums, DNFs | `.rolling().shift(1)` |
| Track-specific | DriverTrackAvg, DriverTrackBest, TeamTrackAvg, TeamCircuitBest, CircuitAvgPosition, CircuitBestPosition, CircuitRacesCount | driver: `expanding().shift(1)`; team/circuit: previous races only |
| Momentum | PointsMomentum, WinStreak, PodiumStreak, PointsFinishStreak, RecentReliability, GapToLeader | `.shift(1)` |
| Team | TeamYearPoints, TeamYearAvgPosition, TeamRaceAvgPosition, TeamYearReliability, TeamYearBest, TeamRecentForm | aggregated per race, accumulated over previous races only |
| Qualifying/race pace | GridPosition (raw), AvgRacePaceVsQuali, QualifyingAdvantage | GridPosition is current race; rolling averages `.shift(1)` |
| Championship | ChampionshipPoints, ChampionshipPosition, FightingForTitle, GapToLeader | points before the race; grouped `.rank()` |
| Experience | CareerRaceCount, CareerWins, CareerPodiums, CareerPoints, RacesWithTeam | `expanding().shift(1)` |
| Qualifying form | GridPosition_Rolling_3, GridPosition_Rolling_5, TeamMateGridGap | `.rolling().shift(1)`; teammate gap excludes the driver's own grid slot |

Missing values (debuts, new circuits) stay NaN in the feature file and are imputed with **training-split medians** inside the saved pipeline. At prediction time a missing track/team history uses that neutral default — never the driver's row from a different circuit.

---

## API Reference

All endpoints are served from `http://127.0.0.1:5001`.

### `GET /api/model-info`

Returns model load status and metadata.

```json
{
  "loaded": true,
  "metadata": {
    "features": 50,
    "drivers": 22,
    "teams": 11,
    "races": 24,
    "season": 2026,
    "accuracy": "40.9%",
    "model_type": "5-Algorithm Ensemble",
    "track_aware": true,
    "defending_champion": "Lando Norris (#1)",
    "history_seasons": [2023, 2024, 2025]
  }
}
```

All counts, the season and the defending champion are read from the season's reference CSVs.

```json
{
}
```

### `GET /api/races`

Returns the season calendar with status (`completed` / `today` / `upcoming`) and sprint flags.

```json
[
  {
    "round": 3,
    "name": "Japanese Grand Prix",
    "location": "Suzuka",
    "date": "2026-03-29",
    "formatted_date": "Mar 29, 2026",
    "status": "completed",
    "has_sprint": false,
    "is_sprint_race": false
  }
]
```

### `GET /api/drivers`

Returns the season's drivers with number, code, name, team, championships.

### `GET /api/default-grid`

Returns a championship-order grid (suitable as a starting point for predictions).

```json
{
  "status": "success",
  "grid_positions": {
    "VER": 1, "NOR": 2, "HAM": 3, "ALO": 4, "RUS": 5
  }
}
```

### `POST /api/predict`

**Request:**
```json
{
  "race": "Japanese Grand Prix",
  "grid_positions": {
    "VER": 1, "HAM": 2, "LEC": 3, "NOR": 4, "RUS": 5,
    "PIA": 6, "ANT": 7, "ALO": 8, "STR": 9, "HAD": 10,
    "HUL": 11, "BOR": 12, "PER": 13, "BOT": 14, "GAS": 15,
    "COL": 16, "ALB": 17, "SAI": 18, "LAW": 19, "LIN": 20,
    "OCO": 21, "BEA": 22
  }
}
```

**Response:**
```json
{
  "status": "success",
  "race": "Japanese Grand Prix",
  "predictions": [
    {
      "position": 1,
      "predictedPosition": 2.09,
      "driverCode": "VER",
      "driverName": "Max Verstappen",
      "team": "Red Bull Racing",
      "driverNumber": 3,
      "gridPosition": 1,
      "positionsGained": 0
    }
  ]
}
```

**Validation rules:**
- Every driver of the season (N = number of drivers in `{season}_drivers.csv`) is required
- Grid positions must be integers 1–N, all unique; invalid values return **HTTP 400**
- `race` must exactly match a name from `GET /api/races`
- Returned `position` values are always the unique ranks 1..N

### `GET /health`

```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2026-03-30T05:30:00"
}
```

---

## Auto-Retrain Pipeline

After each race weekend, run:

```bash
# Retrain after a specific round
python auto_retrain.py --round 3

# Auto-detect latest completed race by date
python auto_retrain.py --auto

# Collect every completed round of Config.SEASON not yet stored (used by cron)
python auto_retrain.py --all

# Rebuild features and retrain from local data only
python auto_retrain.py --retrain-only
```

**What it does:**
1. Fetches race results from FastF1 for the given round (DNFs encoded explicitly)
2. Appends new rows to `data/raw/historical_race_results.csv` (skip-if-exists safe)
3. Calls `build_features.py` on the updated dataset → saves `f1_race_features.csv`
4. Calls `train_model.py` → overwrites saved model artifacts

**GitHub Actions** (`auto-retrain.yml`) runs `python auto_retrain.py --all` on Mondays and Tuesdays at 06:00 UTC, re-runs the app tests against the new model, and commits `model/saved_models/` + the raw results CSV with the built-in `GITHUB_TOKEN` (Render redeploys from `main`). Failures fail the job; nothing is swallowed.

---

## New Season (2027 and beyond)

```bash
# 1. Create reference files: FastF1 schedule + previous season's lineup as a template
python season_data.py rollover --season 2027        # add --offline to shift last year's calendar
# 2. Edit data/reference/2027_drivers.csv / 2027_teams.csv for driver moves, new teams
#    (put old team names in HistoricalNames so team history carries over) and set
#    CircuitKey for new venues (blank = no history).
python season_data.py show --season 2027
# 3. Retrain - the app, training and automation pick up 2027 automatically
python feature_engineering/build_features.py && python model/train_model.py
```

`Config.SEASON` resolves to `TARGET_SEASON` if set, else the newest season with all three reference files. History used for training is the `HISTORY_SEASONS` (default 3) seasons before it.

---

## Deployment

### Render (recommended)

1. Push to GitHub
2. Create a new **Web Service** on [render.com](https://render.com), connect the repository
3. Set:
   - **Build command**: `pip install -r requirements.txt`
   - **Start command**: `gunicorn app.app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120` (same as `render.yaml`, `Procfile`, `railway.json`)
   - **Environment variables**: `SECRET_KEY` = any random string; optional `CORS_ORIGINS` (comma-separated, defaults to localhost only — the UI is same-origin), `TARGET_SEASON`
4. The model loads when gunicorn imports `app.app`; check `/health` for `"model_loaded": true`.

Windows: `python app/serve_windows.py` (waitress). Local dev: `python app/app.py`.

---

## 2026 Season (reference data example)

**22 drivers, 11 teams, 24 races — 6 sprint weekends**

| Team | Drivers | Engine |
|------|---------|--------|
| McLaren | Lando Norris (#1), Oscar Piastri (#81) | Mercedes |
| Red Bull Racing | Max Verstappen (#3), Isack Hadjar (#6) | Red Bull Ford |
| Mercedes | George Russell (#63), Andrea Kimi Antonelli (#12) | Mercedes |
| Ferrari | Charles Leclerc (#16), Lewis Hamilton (#44) | Ferrari |
| Aston Martin | Fernando Alonso (#14), Lance Stroll (#18) | Honda |
| Audi | Nico Hulkenberg (#27), Gabriel Bortoleto (#5) | Audi |
| Cadillac | Sergio Perez (#11), Valtteri Bottas (#77) | Ferrari |
| Alpine | Pierre Gasly (#10), Franco Colapinto (#43) | Mercedes |
| Williams | Alexander Albon (#23), Carlos Sainz (#55) | Mercedes |
| RB | Liam Lawson (#30), Arvid Lindblad (#41) | Red Bull Ford |
| Haas | Esteban Ocon (#31), Oliver Bearman (#87) | Ferrari |

**Sprint weekends:** Chinese GP, Miami GP, Canadian GP, British GP, Dutch GP, Singapore GP

---

## Technical Stack

| Layer | Technology |
|-------|-----------|
| ML | scikit-learn (Ridge, Lasso, RF, GB, Stacking), XGBoost |
| Data | pandas, numpy, FastF1 |
| Backend | Python 3.11, Flask 3.0, Flask-CORS |
| Frontend | HTML5, CSS3 (F1 dark theme), vanilla JavaScript |
| CI/CD | GitHub Actions, pytest |

---

## Disclaimer

This project is built for F1 fans and data science enthusiasts. Predictions are based on historical race data and machine learning models. They are for entertainment purposes only and should not be used for betting or commercial purposes.

---

## Acknowledgements

- [FastF1](https://github.com/theOehrly/Fast-F1) — F1 timing and telemetry data
- scikit-learn, XGBoost, pandas, Flask — the foundation
- The F1 community for feedback and circuit knowledge
